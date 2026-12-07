"""Gráficos e mapas da Análise Municipal Detalhada."""

from __future__ import annotations

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.geo_analysis import SpatialAnalysisResult
from src.visualizations._common import _esc, _fmt_address, _safe_float, _safe_int


def create_city_folium_map(city_name: str, spatial: SpatialAnalysisResult) -> folium.Map:
    """Constrói mapa Folium interativo com limite municipal, Voronoi recortado, Fecho Convexo e UBS."""
    poly = spatial.city_polygon_wgs84
    if poly is None or getattr(poly, "is_empty", False):
        return folium.Map(location=[-23.55, -46.63], zoom_start=7, tiles="OpenStreetMap", control_scale=True)
    minx, miny, maxx, maxy = poly.bounds
    center_lat = (miny + maxy) / 2.0
    center_lon = (minx + maxx) / 2.0

    m = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    # 1. Limite municipal
    boundary_group = folium.FeatureGroup(name="Limite Municipal (IBGE)", show=True)
    folium.GeoJson(
        data=poly.__geo_interface__,
        style_function=lambda _: {
            "fillColor": "#0F766E",
            "color": "#0F172A",
            "weight": 2.2,
            "fillOpacity": 0.04,
        },
        tooltip=f"Município: {_esc(city_name)} ({spatial.city_area_km2:,.1f} km²)",
    ).add_to(boundary_group)
    boundary_group.add_to(m)

    # 2. Diagrama de Voronoi recortado (colorido pela área de abrangência em km²)
    if spatial.voronoi_gdf_wgs84 is not None and not spatial.voronoi_gdf_wgs84.empty:
        vor_gdf = spatial.voronoi_gdf_wgs84
        vmin = float(vor_gdf["area_km2"].min())
        vmax = float(vor_gdf["area_km2"].max())
        if vmax <= vmin:
            vmax = vmin + 1.0

        colormap = cm.LinearColormap(
            colors=["#10B981", "#F59E0B", "#EF4444"],
            vmin=vmin,
            vmax=vmax,
            caption="Área da célula de Voronoi (km²) — áreas maiores indicam maior dispersão / vazio assistencial",
        )
        colormap.add_to(m)

        vor_group = folium.FeatureGroup(name="Células de Voronoi (Área de Abrangência)", show=True)
        for _, row in vor_gdf.iterrows():
            area_val = _safe_float(row.get("area_km2"), 0.0)
            fill_hex = colormap(area_val)
            folium.GeoJson(
                data=row.geometry.__geo_interface__,
                style_function=lambda _, c=fill_hex: {
                    "fillColor": c,
                    "color": "#334155",
                    "weight": 1.0,
                    "fillOpacity": 0.35,
                },
                tooltip=f"<b>{_esc(row.get('ubs_nome'), 'UBS')}</b><br>Área de influência: {area_val:,.2f} km²",
            ).add_to(vor_group)
        vor_group.add_to(m)

    # 3. Fecho Convexo (Convex Hull)
    if spatial.convex_hull_wgs84 is not None:
        hull_group = folium.FeatureGroup(name="Fecho Convexo das UBS (Convex Hull)", show=False)
        folium.GeoJson(
            data=spatial.convex_hull_wgs84.__geo_interface__,
            style_function=lambda _: {
                "fillColor": "#0284C7",
                "color": "#0369A1",
                "weight": 2.0,
                "dashArray": "6 4",
                "fillOpacity": 0.14,
            },
            tooltip=(
                f"Fecho Convexo: {spatial.convex_hull_area_km2:,.1f} km² "
                f"({spatial.convex_hull_coverage_pct:.1f}% do município)"
            ),
        ).add_to(hull_group)
        hull_group.add_to(m)

    # 4. Marcadores das UBS (diferenciando turno noturno/24h de diurno)
    if not spatial.ubs_inside_gdf.empty:
        ubs_day_group = folium.FeatureGroup(name="UBS — Turno Diurno (CNES)", show=True)
        ubs_night_group = folium.FeatureGroup(name="UBS — Turno Noturno / 24h (CNES)", show=True)

        for _, row in spatial.ubs_inside_gdf.iterrows():
            is_night = bool(row.get("atende_noite", False))
            color = "#059669" if is_night else "#0284C7"
            badge = "Turno Estendido / 24h" if is_night else "Turno Diurno"

            nome_esc = _esc(row.get("nome_fantasia"), "UBS")
            endereco = _fmt_address(row)
            bairro = _esc(row.get("bairro"), "Não informado")
            turno = _esc(row.get("turno_atendimento"), "Não informado")
            cnes = _esc(row.get("codigo_cnes"), "")
            tipo = _esc(row.get("tipo_unidade"), "UBS")
            tel = _esc(row.get("telefone"), "Não informado")
            doses_ubs = _safe_int(row.get("doses_aplicadas_mes"), 0)
            top_vacs_txt = _esc(row.get("top_vacinas_resumo"), "Sem registros no período")

            popup_html = f"""
            <div style="font-family: sans-serif; min-width: 245px; font-size: 12.5px;">
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">{nome_esc}</div>
                <span style="background: {color}; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px;">
                    {badge}
                </span>
                <span style="background: #0F172A; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px; margin-left: 4px;">
                    {doses_ubs:,} doses/mês
                </span>
                <hr style="margin: 6px 0; border: none; border-top: 1px solid #E2E8F0;">
                <b>CNES:</b> {cnes}<br>
                <b>Tipo:</b> {tipo}<br>
                <b>Endereço:</b> {endereco}<br>
                <b>Bairro:</b> {bairro}<br>
                <b>Turno:</b> {turno}<br>
                <b>Telefone:</b> {tel}
                <hr style="margin: 6px 0; border: none; border-top: 1px solid #E2E8F0;">
                <b>Top vacinas no mês (PNI):</b><br>
                <span style="color: #334155;">{top_vacs_txt}</span>
            </div>
            """

            marker = folium.CircleMarker(
                location=[float(row["latitude"]), float(row["longitude"])],
                radius=6.5 if is_night else 5,
                color="#FFFFFF",
                weight=1.5,
                fill=True,
                fill_color=color,
                fill_opacity=0.92,
                tooltip=f"{nome_esc} | {doses_ubs:,} doses/mês ({badge})",
                popup=folium.Popup(popup_html, max_width=320),
            )
            marker.add_to(ubs_night_group if is_night else ubs_day_group)

        ubs_day_group.add_to(m)
        ubs_night_group.add_to(m)

    m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(20, 20))
    folium.LayerControl(collapsed=False).add_to(m)
    return m


def create_peer_comparison_chart(
    city_row: pd.Series,
    peers_df: pd.DataFrame,
    state_median_rate: float,
) -> go.Figure:
    """Gráfico de barras comparando o ritmo vacinal da cidade selecionada com seus 5 pares similares."""
    names = [str(city_row["municipio"])]
    rates = [float(city_row["doses_por_1000_hab"])]
    colors = ["#0F766E"]
    hover_texts = [
        f"<b>{city_row['municipio']} (Selecionada)</b><br>"
        f"Doses/1.000 hab.: {city_row['doses_por_1000_hab']:.1f}<br>"
        f"Doses no mês: {int(city_row['doses_aplicadas_mes']):,}<br>"
        f"UBS: {int(city_row['total_ubs_cnes'])}"
    ]

    for _, p in peers_df.iterrows():
        names.append(str(p["municipio"]))
        rates.append(float(p["doses_por_1000_hab"]))
        colors.append("#64748B" if float(p["doses_por_1000_hab"]) <= rates[0] else "#0284C7")
        hover_texts.append(
            f"<b>{p['municipio']}</b> (Similaridade: {p.get('similaridade_pct', 0):.0f}%)<br>"
            f"Doses/1.000 hab.: {p['doses_por_1000_hab']:.1f}<br>"
            f"Doses no mês: {int(p['doses_aplicadas_mes']):,}<br>"
            f"UBS: {int(p['total_ubs_cnes'])}"
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=rates,
                marker_color=colors,
                text=[f"{r:.1f}" for r in rates],
                textposition="outside",
                hovertext=hover_texts,
                hoverinfo="text",
            )
        ]
    )

    fig.add_hline(
        y=state_median_rate,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Mediana SP ({state_median_rate:.1f})",
        annotation_position="top right",
    )

    fig.update_layout(
        title="Ritmo Vacinal (Doses / 1.000 hab.) vs. Cidades Similares",
        yaxis_title="Doses aplicadas por 1.000 hab. (mês)",
        xaxis_title="",
        template="plotly_white",
        height=400,
        margin=dict(t=55, b=40, l=40, r=20),
        yaxis=dict(range=[0, max(max(rates) * 1.2, state_median_rate * 1.2, 10)]),
    )
    return fig


def create_vaccines_chart(city_vaccines_df: pd.DataFrame, city_name: str) -> go.Figure:
    """Gráfico horizontal com os 10 imunobiológicos mais aplicados no município (PNI)."""
    top = city_vaccines_df.nlargest(10, "doses").sort_values("doses", ascending=True)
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
        title=f"Top Imunobiológicos Aplicados em {city_name}",
        xaxis_title="Doses aplicadas no período",
        yaxis_title="",
        template="plotly_white",
        height=390,
        margin=dict(t=50, b=35, l=10, r=60),
    )
    return fig


def create_efficiency_quadrant_chart(
    municipios_df: pd.DataFrame,
    selected_ibge: int,
    peer_ibges: list[int],
) -> go.Figure:
    """Quadrantes de eficiência: Investimento em Saúde per capita (SICONFI) vs. Ritmo Vacinal (PNI)."""
    df = municipios_df.dropna(subset=["investimento_saude_per_capita", "doses_por_1000_hab"]).copy()
    if df.empty:
        return go.Figure()

    # Limita outliers extremos (p99) apenas na visualização para não esmagar o gráfico
    x_cap = float(df["investimento_saude_per_capita"].quantile(0.99))
    y_cap = float(df["doses_por_1000_hab"].quantile(0.99))
    med_x = float(df["investimento_saude_per_capita"].median())
    med_y = float(df["doses_por_1000_hab"].median())

    others = df[~df["codigo_ibge"].isin([selected_ibge] + peer_ibges)]
    peers = df[df["codigo_ibge"].isin(peer_ibges)]
    sel = df[df["codigo_ibge"] == selected_ibge]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=others["investimento_saude_per_capita"].clip(upper=x_cap),
            y=others["doses_por_1000_hab"].clip(upper=y_cap),
            mode="markers",
            name="Demais municípios de SP",
            marker=dict(size=6, color="#CBD5E1", opacity=0.65),
            text=others["municipio"],
            customdata=np.stack(
                [others["investimento_saude_per_capita"], others["doses_por_1000_hab"]], axis=-1
            ),
            hovertemplate="<b>%{text}</b><br>Saúde per capita: R$ %{customdata[0]:,.0f}<br>Doses/1.000 hab.: %{customdata[1]:.1f}<extra></extra>",
        )
    )

    if not peers.empty:
        fig.add_trace(
            go.Scatter(
                x=peers["investimento_saude_per_capita"].clip(upper=x_cap),
                y=peers["doses_por_1000_hab"].clip(upper=y_cap),
                mode="markers+text",
                name="Cidades Similares (kNN)",
                text=peers["municipio"],
                textposition="top center",
                textfont=dict(size=10, color="#0369A1"),
                marker=dict(size=11, color="#0284C7", line=dict(width=1.5, color="#FFFFFF")),
                customdata=np.stack(
                    [peers["investimento_saude_per_capita"], peers["doses_por_1000_hab"]], axis=-1
                ),
                hovertemplate="<b>%{text} (Similar)</b><br>Saúde per capita: R$ %{customdata[0]:,.0f}<br>Doses/1.000 hab.: %{customdata[1]:.1f}<extra></extra>",
            )
        )

    if not sel.empty:
        fig.add_trace(
            go.Scatter(
                x=sel["investimento_saude_per_capita"].clip(upper=x_cap),
                y=sel["doses_por_1000_hab"].clip(upper=y_cap),
                mode="markers+text",
                name="Cidade Selecionada",
                text=sel["municipio"],
                textposition="bottom center",
                textfont=dict(size=11, color="#0F766E"),
                marker=dict(size=15, symbol="star", color="#0F766E", line=dict(width=1.5, color="#FFFFFF")),
                customdata=np.stack(
                    [sel["investimento_saude_per_capita"], sel["doses_por_1000_hab"]], axis=-1
                ),
                hovertemplate="<b>%{text} (Selecionada)</b><br>Saúde per capita: R$ %{customdata[0]:,.0f}<br>Doses/1.000 hab.: %{customdata[1]:.1f}<extra></extra>",
            )
        )

    fig.add_vline(x=med_x, line_dash="dash", line_color="#94A3B8", annotation_text=f"Mediana Saúde: R$ {med_x:,.0f}")
    fig.add_hline(y=med_y, line_dash="dash", line_color="#94A3B8", annotation_text=f"Mediana Fluxo: {med_y:.1f}")

    fig.update_layout(
        title="Eficiência em Saúde Pública: Investimento per capita (SICONFI) × Fluxo Vacinal (PNI)",
        xaxis_title="Investimento anual em Saúde per capita (R$)",
        yaxis_title="Doses aplicadas / 1.000 hab. (mês)",
        template="plotly_white",
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=40, l=45, r=20),
    )
    return fig


def create_epidemiological_comparison_chart(
    city_row: pd.Series,
    peers_df: pd.DataFrame,
    metric_col: str,
    title: str,
    yaxis_label: str,
    bar_color: str = "#DC2626",
) -> go.Figure:
    """Compara incidência de doença imunoprevenível (SRAG ou Dengue / 100k hab.) entre a cidade e seus pares."""
    names = [str(city_row["municipio"])]
    vals = [float(city_row.get(metric_col, 0) or 0)]
    colors = [bar_color]

    for _, p in peers_df.iterrows():
        names.append(str(p["municipio"]))
        vals.append(float(p.get(metric_col, 0) or 0))
        colors.append("#94A3B8")

    fig = go.Figure(
        data=[
            go.Bar(
                x=names,
                y=vals,
                marker_color=colors,
                text=[f"{v:.1f}" for v in vals],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        yaxis_title=yaxis_label,
        template="plotly_white",
        height=360,
        margin=dict(t=50, b=35, l=40, r=20),
        yaxis=dict(range=[0, max(max(vals) * 1.25, 5)]),
    )
    return fig


def create_ipv_pillars_chart(city_row: pd.Series) -> go.Figure:
    """Gráfico horizontal dos 4 pilares do Índice de Prioridade Vacinal (IPV) para um município."""
    pillars = [
        ("Infraestrutura / UBS (25%)", float(city_row.get("score_infraestrutura", 0))),
        ("Ritmo Vacinal & Evasão (30%)", float(city_row.get("score_fluxo_vacinal", 0))),
        ("Risco Epidemiológico (25%)", float(city_row.get("score_epidemiologico", 0))),
        ("Vulnerabilidade Sociofiscal (20%)", float(city_row.get("score_sociofiscal", 0))),
    ]
    names = [p[0] for p in pillars][::-1]
    vals = [p[1] for p in pillars][::-1]
    colors = ["#DC2626" if v >= 70 else ("#EA580C" if v >= 55 else ("#D97706" if v >= 40 else "#059669")) for v in vals]

    fig = go.Figure(
        data=[
            go.Bar(
                x=vals,
                y=names,
                orientation="h",
                marker_color=colors,
                text=[f"{v:.1f} / 100" for v in vals],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=f"Composição do IPV ({city_row.get('ipv_score', 0):.1f} / 100 — {city_row.get('ipv_faixa', '')})",
        xaxis=dict(range=[0, 115], title="Urgência (0 = controlada, 100 = crítica)"),
        yaxis_title="",
        template="plotly_white",
        height=260,
        margin=dict(t=45, b=35, l=10, r=30),
    )
    return fig


def create_city_history_timeline_chart(hist_mun_df: pd.DataFrame, city_name: str) -> go.Figure:
    """Série histórica 2020–2026: Doses SUS vs. Privado e Fim de Semana no município."""
    if hist_mun_df.empty:
        return go.Figure()
    df = hist_mun_df.sort_values(["ano", "mes"]).copy()
    df["periodo"] = df["ano"].astype(str) + "-" + df["mes"].astype(int).astype(str).str.zfill(2)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["periodo"], y=df["doses_sus"], name="SUS (Público)", marker_color="#0F766E"))
    fig.add_trace(go.Bar(x=df["periodo"], y=df["doses_privado"], name="Privado / Outros", marker_color="#64748B"))
    fig.add_trace(
        go.Scatter(
            x=df["periodo"],
            y=df["doses_fim_de_semana"],
            name="Doses em Fins de Semana (Sáb/Dom)",
            mode="lines+markers",
            line=dict(color="#EA580C", width=2.5),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title=f"Evolução Histórica da Vacinação — {city_name} (SUS vs. Privado e Fins de Semana)",
        barmode="stack",
        xaxis_title="Competência (Ano-Mês)",
        yaxis_title="Doses aplicadas no mês",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=45, l=45, r=20),
    )
    return fig


def create_city_age_history_chart(hist_mun_df: pd.DataFrame, city_name: str) -> go.Figure:
    """Evolução histórica 2020–2026 da vacinação por faixa etária no município."""
    if hist_mun_df.empty:
        return go.Figure()
    df = hist_mun_df.sort_values(["ano", "mes"]).copy()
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
        title=f"Perfil Etário da Vacinação ao Longo do Tempo — {city_name}",
        barmode="stack",
        xaxis_title="Competência (Ano-Mês)",
        yaxis_title="Doses aplicadas",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=45, l=45, r=20),
    )
    return fig


def create_age_pyramid_chart(
    city_pyr_df: pd.DataFrame,
    city_name: str,
    state_pyr_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Pirâmide etária (IBGE Censo 2022) espelhada (Homens × Mulheres) em % da população, com contorno do Estado SP."""
    if city_pyr_df.empty:
        return go.Figure()

    df = city_pyr_df.sort_values("ordem_faixa").copy()
    tot_city = max(float(df["total"].sum()), 1.0)
    df["pct_h"] = df["homens"] / tot_city * 100.0
    df["pct_m"] = df["mulheres"] / tot_city * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=df["faixa_etaria"],
            x=-df["pct_h"],
            orientation="h",
            name="Homens",
            marker_color="#0284C7",
            opacity=0.88,
            customdata=np.column_stack([df["homens"], df["pct_h"]]),
            hovertemplate="<b>%{y} — Homens</b><br>Habitantes: %{customdata[0]:,.0f}<br>Participação: %{customdata[1]:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=df["faixa_etaria"],
            x=df["pct_m"],
            orientation="h",
            name="Mulheres",
            marker_color="#E11D48",
            opacity=0.88,
            customdata=np.column_stack([df["mulheres"], df["pct_m"]]),
            hovertemplate="<b>%{y} — Mulheres</b><br>Habitantes: %{customdata[0]:,.0f}<br>Participação: %{customdata[1]:.2f}%<extra></extra>",
        )
    )

    max_pct = max(float(df["pct_h"].max()), float(df["pct_m"].max()), 1.0)

    if state_pyr_df is not None and not state_pyr_df.empty:
        sp = state_pyr_df.groupby(["ordem_faixa", "faixa_etaria"], as_index=False)[["homens", "mulheres", "total"]].sum()
        sp = sp.sort_values("ordem_faixa")
        tot_sp = max(float(sp["total"].sum()), 1.0)
        sp_pct_h = sp["homens"] / tot_sp * 100.0
        sp_pct_m = sp["mulheres"] / tot_sp * 100.0
        max_pct = max(max_pct, float(sp_pct_h.max()), float(sp_pct_m.max()))
        fig.add_trace(
            go.Scatter(
                y=sp["faixa_etaria"],
                x=-sp_pct_h,
                mode="lines",
                name="Perfil SP (Homens)",
                line=dict(color="#0F172A", width=1.6, dash="dot"),
                hovertemplate="<b>Estado SP — Homens (%{y})</b>: %{customdata:.2f}%<extra></extra>",
                customdata=sp_pct_h,
            )
        )
        fig.add_trace(
            go.Scatter(
                y=sp["faixa_etaria"],
                x=sp_pct_m,
                mode="lines",
                name="Perfil SP (Mulheres)",
                line=dict(color="#334155", width=1.6, dash="dot"),
                showlegend=False,
                hovertemplate="<b>Estado SP — Mulheres (%{y})</b>: %{customdata:.2f}%<extra></extra>",
                customdata=sp_pct_m,
            )
        )

    limit = round(max_pct * 1.18, 1)
    step = 1.0 if limit <= 5 else (2.0 if limit <= 10 else 3.0)
    pos_ticks = np.arange(0, limit + step * 0.5, step)
    tick_vals = sorted(set([-v for v in pos_ticks if v > 0] + [v for v in pos_ticks]))
    tick_text = [f"{abs(v):.0f}%" for v in tick_vals]

    fig.update_layout(
        title=f"Pirâmide Etária — {city_name} vs. Estado de SP (IBGE Censo 2022)",
        barmode="overlay",
        bargap=0.08,
        xaxis=dict(
            title="% da população total (← Homens | Mulheres →)",
            range=[-limit, limit],
            tickvals=tick_vals,
            ticktext=tick_text,
            zeroline=True,
            zerolinecolor="#475569",
            zerolinewidth=1.4,
        ),
        yaxis=dict(title="Faixa etária", categoryorder="array", categoryarray=df["faixa_etaria"].tolist()),
        template="plotly_white",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=45, l=95, r=25),
    )
    return fig


def create_age_vaccination_rate_chart(
    city_row: pd.Series,
    state_medians: dict[str, float | None],
    city_name: str,
) -> go.Figure:
    """Compara o ritmo vacinal (doses / 1.000 hab. do público-alvo) nas 5 faixas etárias PNI vs. Mediana SP."""
    bands = [
        ("0–4 anos (Infantil)", "doses_0_4_por_1000_criancas", "pop_0_4_2026"),
        ("5–11 anos (Crianças)", "doses_5_11_por_1000", "pop_5_11_2026"),
        ("12–17 anos (Adolesc.)", "doses_12_17_por_1000", "pop_12_17_2026"),
        ("18–59 anos (Adultos)", "doses_18_59_por_1000", "pop_18_59_2026"),
        ("60+ anos (Idosos)", "doses_60_mais_por_1000_idosos", "pop_60_mais_2026"),
    ]
    labels, city_vals, sp_vals, pops = [], [], [], []
    for lbl, rate_col, pop_col in bands:
        c_val = _safe_float(city_row.get(rate_col), np.nan)
        s_val = _safe_float(state_medians.get(rate_col), np.nan)
        if np.isnan(c_val) and np.isnan(s_val):
            continue
        labels.append(lbl)
        city_vals.append(0.0 if np.isnan(c_val) else c_val)
        sp_vals.append(0.0 if np.isnan(s_val) else s_val)
        pops.append(_safe_int(city_row.get(pop_col), 0))

    if not labels:
        return go.Figure()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name=city_name,
            x=labels,
            y=city_vals,
            marker_color="#0F766E",
            text=[f"{v:.1f}" for v in city_vals],
            textposition="outside",
            customdata=pops,
            hovertemplate="<b>%{x}</b><br>" + _esc(city_name) + ": %{y:.1f} doses/1.000 hab. da faixa<br>Pop. alvo 2026: %{customdata:,}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Mediana SP (645 cidades)",
            x=labels,
            y=sp_vals,
            marker_color="#94A3B8",
            text=[f"{v:.1f}" for v in sp_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Mediana SP: %{y:.1f} doses/1.000 hab. da faixa<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Ritmo Vacinal por Público-Alvo — {city_name} vs. Mediana SP (PNI × IBGE)",
        barmode="group",
        xaxis_title="Faixa etária (recorte exato PNI × Censo IBGE 2022)",
        yaxis_title="Doses / 1.000 habitantes da faixa etária",
        template="plotly_white",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=45, l=45, r=20),
    )
    return fig
