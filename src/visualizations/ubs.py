"""Gráficos e mapas por UBS / Posto SUS."""

from __future__ import annotations

import folium
import pandas as pd
import plotly.graph_objects as go

from src.visualizations._common import _esc, _fmt_address, _safe_float, _safe_int


def create_ubs_workload_chart(city_ubs_df: pd.DataFrame, city_name: str, top_n: int = 15) -> go.Figure:
    """Ranking horizontal das UBS que mais aplicaram doses no município no mês (carga operacional)."""
    if city_ubs_df.empty or "doses_aplicadas_mes" not in city_ubs_df.columns:
        return go.Figure()

    top = city_ubs_df.nlargest(top_n, "doses_aplicadas_mes").sort_values("doses_aplicadas_mes", ascending=True)
    colors = ["#059669" if bool(n) else "#0284C7" for n in top["atende_noite"]]
    labels = [
        f"{name[:34]}..." if len(str(name)) > 36 else str(name)
        for name in top["nome_fantasia"]
    ]

    fig = go.Figure(
        data=[
            go.Bar(
                x=top["doses_aplicadas_mes"],
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{int(v):,}" for v in top["doses_aplicadas_mes"]],
                textposition="outside",
                hovertext=[
                    f"<b>{r['nome_fantasia']}</b><br>CNES: {r['codigo_cnes']}<br>"
                    f"Bairro: {r['bairro']}<br>Doses no mês: {int(r['doses_aplicadas_mes']):,}<br>"
                    f"Top vacinas: {r.get('top_vacinas_resumo', '')}"
                    for _, r in top.iterrows()
                ],
                hoverinfo="text",
            )
        ]
    )
    fig.update_layout(
        title=f"Top {min(top_n, len(top))} UBS por Volume de Doses Aplicadas — {city_name}",
        xaxis_title="Doses aplicadas no período (verde = turno noturno/24h)",
        yaxis_title="",
        template="plotly_white",
        height=max(320, 28 * len(top) + 90),
        margin=dict(t=50, b=35, l=10, r=70),
    )
    return fig


def create_ubs_vaccines_chart(ubs_vaccines_df: pd.DataFrame, ubs_name: str) -> go.Figure:
    """Gráfico horizontal com os tipos de vacinas aplicados em uma UBS específica."""
    if ubs_vaccines_df.empty:
        return go.Figure()

    top = ubs_vaccines_df.nlargest(15, "doses").sort_values("doses", ascending=True)
    fig = go.Figure(
        data=[
            go.Bar(
                x=top["doses"],
                y=top["vacina"],
                orientation="h",
                marker_color="#0F766E",
                text=[f"{int(v):,}" for v in top["doses"]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"Vacinas Aplicadas — {ubs_name}",
        xaxis_title="Doses aplicadas no período (PNI)",
        yaxis_title="",
        template="plotly_white",
        height=max(320, 26 * len(top) + 90),
        margin=dict(t=50, b=35, l=10, r=60),
    )
    return fig


def create_ubs_history_chart(hist_ubs_df: pd.DataFrame, ubs_name: str) -> go.Figure:
    """Série histórica 2020–2026 de doses aplicadas em uma UBS específica."""
    if hist_ubs_df.empty:
        return go.Figure()
    df = hist_ubs_df.sort_values(["ano", "mes"]).copy()
    df["periodo"] = df["ano"].astype(str) + "-" + df["mes"].astype(int).astype(str).str.zfill(2)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["periodo"],
            y=df["doses_total"],
            name="Total de doses no posto",
            marker_color="#0F766E",
            text=[f"{int(v):,}" for v in df["doses_total"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["periodo"],
            y=df["doses_fim_de_semana"],
            name="Fins de semana",
            mode="lines+markers",
            line=dict(color="#EA580C", width=2.2),
        )
    )
    fig.update_layout(
        title=f"Histórico de Vacinação do Posto — {ubs_name[:42]}",
        xaxis_title="Competência (Ano-Mês)",
        yaxis_title="Doses aplicadas",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(t=55, b=85, l=45, r=20),
    )
    return fig


def create_ubs_detail_folium_map(
    ubs_row: pd.Series,
    nearby_ubs_df: pd.DataFrame,
    voronoi_row: pd.Series | None = None,
) -> folium.Map:
    """Mapa Folium focado em uma UBS específica, com raios de 1 km/2 km, Voronoi (se disponível) e vizinhas."""
    lat = _safe_float(ubs_row.get("latitude"), -23.55)
    lon = _safe_float(ubs_row.get("longitude"), -46.63)

    m = folium.Map(
        location=[lat, lon],
        zoom_start=14,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,
    )

    # 1. Célula de Voronoi (quando disponível, ex.: Capital SP ponderada por setores IBGE 2022)
    if voronoi_row is not None and voronoi_row.get("geometry") is not None:
        vor_geom = voronoi_row["geometry"]
        vor_group = folium.FeatureGroup(name="Área de Influência (Voronoi IBGE 2022)", show=True)
        vor_dist = voronoi_row.get("dist_media_morador_km")
        vor_dist_str = f"{float(vor_dist):.2f} km" if pd.notna(vor_dist) else "—"
        vor_tooltip = (
            f"<b>Célula Voronoi — {_esc(ubs_row.get('nome_fantasia'), 'UBS')}</b><br>"
            f"População 2026: <b>{_safe_int(voronoi_row.get('populacao_voronoi_2026')):,}</b> "
            f"(SUS-dep.: {_safe_int(voronoi_row.get('populacao_sus_voronoi')):,})<br>"
            f"Área: {_safe_float(voronoi_row.get('area_voronoi_km2')):.2f} km² | "
            f"Setores IBGE: {_safe_int(voronoi_row.get('setores_censitarios'))}<br>"
            f"Dist. média morador → UBS: {vor_dist_str}"
        )
        folium.GeoJson(
            data=vor_geom.__geo_interface__,
            style_function=lambda _: {
                "fillColor": "#0F766E",
                "color": "#0F766E",
                "weight": 2.4,
                "fillOpacity": 0.16,
            },
            tooltip=vor_tooltip,
        ).add_to(vor_group)
        vor_group.add_to(m)

    # 2. Raios de referência (1 km e 2 km)
    radii_group = folium.FeatureGroup(name="Raios de referência (1 km e 2 km)", show=True)
    folium.Circle(
        location=[lat, lon],
        radius=1000,
        color="#0F766E",
        weight=1.4,
        dash_array="5 5",
        fill=False,
        tooltip="Raio de 1 km da UBS",
    ).add_to(radii_group)
    folium.Circle(
        location=[lat, lon],
        radius=2000,
        color="#64748B",
        weight=1.2,
        dash_array="6 6",
        fill=False,
        tooltip="Raio de 2 km da UBS",
    ).add_to(radii_group)
    radii_group.add_to(m)

    # 3. UBS vizinhas mais próximas
    if nearby_ubs_df is not None and not nearby_ubs_df.empty:
        near_group = folium.FeatureGroup(name="UBS vizinhas mais próximas", show=True)
        for _, nb in nearby_ubs_df.iterrows():
            if pd.isna(nb.get("latitude")) or pd.isna(nb.get("longitude")):
                continue
            is_night = bool(nb.get("atende_noite", False))
            color = "#059669" if is_night else "#0284C7"
            badge = "Turno Noturno/24h" if is_night else "Turno Diurno"
            doses_nb = _safe_int(nb.get("doses_aplicadas_mes"), 0)
            dist_km = _safe_float(nb.get("distancia_km"), 0.0)
            nb_nome = _esc(nb.get("nome_fantasia"), "UBS")
            end_nb = _fmt_address(nb)
            nb_popup = f"""
            <div style="font-family: sans-serif; min-width: 220px; font-size: 12px;">
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">{nb_nome}</div>
                <span style="background: {color}; color: white; padding: 2px 6px; border-radius: 4px; font-size: 10.5px;">{badge}</span>
                <span style="background: #334155; color: white; padding: 2px 6px; border-radius: 4px; font-size: 10.5px; margin-left: 4px;">{dist_km:.2f} km</span>
                <hr style="margin: 5px 0; border: none; border-top: 1px solid #E2E8F0;">
                <b>CNES:</b> {_esc(nb.get('codigo_cnes'), '')}<br>
                <b>Endereço:</b> {end_nb}<br>
                <b>Bairro:</b> {_esc(nb.get('bairro'), 'Não informado')}<br>
                <b>Doses/mês:</b> {doses_nb:,}
            </div>
            """
            folium.CircleMarker(
                location=[float(nb["latitude"]), float(nb["longitude"])],
                radius=6,
                color="#FFFFFF",
                weight=1.5,
                fill=True,
                fill_color=color,
                fill_opacity=0.9,
                tooltip=f"{nb_nome} ({dist_km:.2f} km • {doses_nb:,} doses/mês)",
                popup=folium.Popup(nb_popup, max_width=290),
            ).add_to(near_group)
        near_group.add_to(m)

    # 4. Marcador destacado da UBS selecionada
    is_sel_night = bool(ubs_row.get("atende_noite", False))
    sel_badge = "Turno Noturno / 24h" if is_sel_night else "Turno Diurno"
    sel_color = "#059669" if is_sel_night else "#0284C7"
    sel_nome = _esc(ubs_row.get("nome_fantasia"), "UBS")
    sel_end = _fmt_address(ubs_row)
    sel_doses = _safe_int(ubs_row.get("doses_aplicadas_mes"), 0)
    sel_popup = f"""
    <div style="font-family: sans-serif; min-width: 245px; font-size: 12.5px;">
        <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">⭐ {sel_nome}</div>
        <span style="background: {sel_color}; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px;">{sel_badge}</span>
        <span style="background: #0F172A; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px; margin-left: 4px;">{sel_doses:,} doses/mês</span>
        <hr style="margin: 6px 0; border: none; border-top: 1px solid #E2E8F0;">
        <b>CNES:</b> {_esc(ubs_row.get('codigo_cnes'), '')}<br>
        <b>Endereço:</b> {sel_end}<br>
        <b>Bairro:</b> {_esc(ubs_row.get('bairro'), 'Não informado')}<br>
        <b>Telefone:</b> {_esc(ubs_row.get('telefone'), 'Não informado')}<br>
        <b>Turno:</b> {_esc(ubs_row.get('turno_atendimento'), 'Não informado')}
    </div>
    """
    folium.Marker(
        location=[lat, lon],
        tooltip=f"UBS Selecionada: {sel_nome}",
        popup=folium.Popup(sel_popup, max_width=320),
        icon=folium.Icon(color="red", icon="plus-sign", prefix="glyphicon"),
    ).add_to(m)

    folium.LayerControl(collapsed=True).add_to(m)
    return m


def create_ubs_age_history_chart(hist_ubs_df: pd.DataFrame, ubs_name: str) -> go.Figure:
    """Evolução histórica 2020–2026 da vacinação por faixa etária em uma UBS específica."""
    if hist_ubs_df.empty:
        return go.Figure()
    df = hist_ubs_df.sort_values(["ano", "mes"]).copy()
    df["periodo"] = df["ano"].astype(str) + "-" + df["mes"].astype(int).astype(str).str.zfill(2)

    age_series = [
        ("doses_0_4", "0–4 anos (Infantil)", "#0284C7"),
        ("doses_5_11", "5–11 anos (Crianças)", "#10B981"),
        ("doses_12_17", "12–17 anos (Adolescentes)", "#F59E0B"),
        ("doses_18_59", "18–59 anos (Adultos)", "#6366F1"),
        ("doses_60_mais", "60+ anos (Idosos)", "#DC2626"),
    ]
    fig = go.Figure()
    for col, label, color in age_series:
        if col in df.columns:
            fig.add_trace(go.Bar(x=df["periodo"], y=df[col], name=label, marker_color=color))

    fig.update_layout(
        title=f"Perfil Etário Histórico — {ubs_name[:42]}",
        barmode="stack",
        xaxis_title="Competência (Ano-Mês)",
        yaxis_title="Doses aplicadas",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        margin=dict(t=55, b=85, l=45, r=20),
    )
    return fig


def create_ubs_city_benchmark_chart(
    city_ubs_df: pd.DataFrame,
    selected_cnes: str,
    city_name: str,
) -> go.Figure:
    """Mostra onde a UBS selecionada se posiciona frente às demais UBS do mesmo município."""
    if city_ubs_df.empty or "doses_aplicadas_mes" not in city_ubs_df.columns:
        return go.Figure()

    df = city_ubs_df.copy()
    df["_cnes"] = df["codigo_cnes"].astype(str).str.zfill(7)
    df["doses_aplicadas_mes"] = pd.to_numeric(df["doses_aplicadas_mes"], errors="coerce").fillna(0.0)
    sel_cnes = str(selected_cnes).zfill(7)
    sel_rows = df[df["_cnes"] == sel_cnes]
    if sel_rows.empty:
        return go.Figure()

    sel_doses = _safe_float(sel_rows["doses_aplicadas_mes"].iloc[0], 0.0)

    # Para municípios menores (<= 15 UBS), compara todas em barras horizontais destacando a selecionada
    if len(df) <= 15:
        df = df.sort_values("doses_aplicadas_mes", ascending=True)
        colors = ["#0F766E" if c == sel_cnes else "#CBD5E1" for c in df["_cnes"]]
        base_labels = [
            f"{str(n)[:32]}..." if len(str(n)) > 34 else str(n) for n in df["nome_fantasia"]
        ]
        # Desambigua rótulos repetidos com o CNES para evitar empilhamento indevido no Plotly
        counts = pd.Series(base_labels).value_counts()
        labels = [
            f"{lbl} ({cnes})" if counts[lbl] > 1 else lbl
            for lbl, cnes in zip(base_labels, df["_cnes"])
        ]
        fig = go.Figure(
            data=[
                go.Bar(
                    x=df["doses_aplicadas_mes"],
                    y=labels,
                    orientation="h",
                    marker_color=colors,
                    text=[f"{int(round(v)):,}" for v in df["doses_aplicadas_mes"]],
                    textposition="outside",
                )
            ]
        )
        fig.update_layout(
            title=f"Carga Mensal vs. Demais UBS de {city_name}",
            xaxis_title="Doses aplicadas no período",
            yaxis_title="",
            template="plotly_white",
            height=max(320, 26 * len(df) + 90),
            margin=dict(t=50, b=35, l=10, r=60),
        )
        return fig

    # Para municípios maiores, mostra histograma da distribuição de carga com a UBS selecionada e mediana destacadas
    med_val = _safe_float(df["doses_aplicadas_mes"].median(), 0.0)
    mean_val = _safe_float(df["doses_aplicadas_mes"].mean(), 0.0)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=df["doses_aplicadas_mes"],
            nbinsx=30,
            marker_color="#94A3B8",
            opacity=0.72,
            name=f"Demais UBS de {city_name} ({len(df)})",
            hovertemplate="Faixa: %{x} doses/mês<br>Unidades: %{y}<extra></extra>",
        )
    )
    fig.add_vline(
        x=med_val,
        line_dash="dash",
        line_color="#475569",
        annotation_text=f"Mediana ({int(round(med_val)):,})",
        annotation_position="top left",
    )
    fig.add_vline(
        x=sel_doses,
        line_width=3,
        line_color="#0F766E",
        annotation_text=f"Selecionada ({int(round(sel_doses)):,})",
        annotation_position="top right",
        annotation_font_color="#0F766E",
    )
    fig.update_layout(
        title=f"Posicionamento da UBS na Rede de {city_name} (Média: {int(round(mean_val)):,} doses/mês)",
        xaxis_title="Doses aplicadas no mês por UBS",
        yaxis_title="Quantidade de UBS",
        template="plotly_white",
        height=390,
        showlegend=False,
        margin=dict(t=55, b=40, l=45, r=25),
    )
    return fig
