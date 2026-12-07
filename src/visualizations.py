"""Visualizações interativas com Folium (mapas geoespaciais) e Plotly (gráficos analíticos)."""

from __future__ import annotations

import html

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.geo_analysis import SpatialAnalysisResult


def _clean_str(val: object, default: str = "Não informado") -> str:
    """Converte campo textual tratando None/NaN/string vazia sem exibir 'nan'."""
    if val is None or pd.isna(val):
        return default
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return default
    return s


def _esc(val: object, default: str = "Não informado") -> str:
    """Limpa e escapa HTML de qualquer texto inserido em popups/tooltips Folium."""
    return html.escape(_clean_str(val, default))


def _safe_int(val: object, default: int = 0) -> int:
    if val is None or pd.isna(val):
        return default
    try:
        return int(round(float(val)))
    except (TypeError, ValueError):
        return default


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None or pd.isna(val):
        return default
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _fmt_address(row: pd.Series) -> str:
    logr = _clean_str(row.get("logradouro"), "")
    num = _clean_str(row.get("numero"), "")
    addr = f"{logr}, {num}".strip(", ")
    return html.escape(addr) if addr else "Não informado"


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


def create_sp_choropleth_map(
    df: pd.DataFrame,
    geometries_gdf,
    metric_col: str,
    metric_label: str,
    color_scale: str = "YlOrRd",
    reverse_scale: bool = False,
) -> go.Figure:
    """Mapa coroplético interativo dos 645 municípios de São Paulo usando GeoJSON simplificado."""
    import json

    geo_simp = geometries_gdf[["codigo_ibge", "geometry"]].copy()
    geo_simp["codigo_ibge_str"] = geo_simp["codigo_ibge"].astype(str)
    # Simplifica levemente a malha (~400m) para renderização instantânea no navegador
    geo_simp["geometry"] = geo_simp["geometry"].simplify(tolerance=0.004, preserve_topology=True)
    geojson_dict = json.loads(geo_simp[["codigo_ibge_str", "geometry"]].to_json())

    plot_df = df.copy()
    plot_df["codigo_ibge_str"] = plot_df["codigo_ibge"].astype(int).astype(str)
    vals = pd.to_numeric(plot_df[metric_col], errors="coerce")

    # Evita que 1–2 outliers extremos (ex: Borá em Saúde/hab.) lavem a escala inteira do mapa
    zmin = float(vals.quantile(0.02)) if vals.notna().any() else 0.0
    zmax = float(vals.quantile(0.98)) if vals.notna().any() else 100.0
    if zmax <= zmin:
        zmax = zmin + 1.0

    hover_text = [
        f"<b>{r['municipio']}</b> ({r.get('porte_populacional', '')})<br>"
        f"{metric_label}: <b>{r[metric_col]:,.2f}</b><br>"
        f"IPV (Prioridade): {r.get('ipv_score', 0):.1f}/100 ({r.get('ipv_faixa', '')})<br>"
        f"Pop. Est. 2026: {int(r['populacao_estimada_2026']):,}<br>"
        f"UBS SUS: {int(r['total_ubs_cnes'])} | Doses/1k: {r['doses_por_1000_hab']:.1f}"
        if pd.notna(r[metric_col])
        else f"<b>{r['municipio']}</b><br>{metric_label}: Sem dado"
        for _, r in plot_df.iterrows()
    ]

    fig = go.Figure(
        data=go.Choropleth(
            geojson=geojson_dict,
            locations=plot_df["codigo_ibge_str"],
            featureidkey="properties.codigo_ibge_str",
            z=vals,
            zmin=zmin,
            zmax=zmax,
            colorscale=color_scale,
            reversescale=reverse_scale,
            marker_line_color="#FFFFFF",
            marker_line_width=0.35,
            text=hover_text,
            hoverinfo="text",
            colorbar=dict(title=metric_label, thickness=14, len=0.75),
        )
    )
    fig.update_geos(
        fitbounds="locations",
        visible=False,
    )
    fig.update_layout(
        title=f"Panorama Estadual de São Paulo — {metric_label}",
        margin=dict(l=0, r=0, t=45, b=0),
        height=520,
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """Matriz de correlação de Spearman entre infraestrutura, finanças, social, vacinação e doenças."""
    col_labels = {
        "ipv_score": "IPV (Prioridade)",
        "doses_por_1000_hab": "Doses / 1k hab.",
        "hab_por_ubs": "Hab. / UBS",
        "pct_ubs_noturnas": "% UBS Noturnas",
        "investimento_saude_per_capita": "Saúde / hab. (R$)",
        "investimento_educacao_per_capita": "Educação / hab. (R$)",
        "idhm_2010": "IDHM",
        "taxa_alfabetizacao_2022": "Alfabetização (%)",
        "srag_por_100k_hab": "SRAG / 100k",
        "dengue_por_100k_hab": "Dengue / 100k",
    }
    cols = [c for c in col_labels if c in df.columns]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr(method="spearman").round(2)
    labels = [col_labels[c] for c in cols]

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            colorscale="RdBu",
            text=corr.values,
            texttemplate="%{text:.2f}",
            textfont=dict(size=10),
            colorbar=dict(title="Spearman ρ"),
        )
    )
    fig.update_layout(
        title="Correlações entre Infraestrutura, Investimento, Perfil Social, Vacinação e Doenças (Spearman)",
        template="plotly_white",
        height=480,
        margin=dict(t=55, b=40, l=20, r=20),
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


def create_methodology_demo_figure() -> go.Figure:
    """Diagrama didático ilustrando Voronoi (áreas de influência) e Fecho Convexo (Convex Hull) em um município fictício."""
    from plotly.subplots import make_subplots
    from scipy.spatial import ConvexHull, Voronoi
    from shapely.geometry import Polygon

    # Município fictício (polígono 10x10 km) e 7 UBS concentradas mais ao centro-oeste
    city_poly = Polygon([(0, 0), (10, 0.5), (9.5, 9.5), (0.8, 10), (0, 5)])
    pts = np.array(
        [
            [2.0, 3.0],
            [3.2, 5.2],
            [2.6, 7.2],
            [4.5, 4.0],
            [5.0, 6.5],
            [6.2, 5.0],
            [3.8, 2.2],
        ]
    )

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Diagrama de Voronoi (Área de Influência por UBS)",
            "Fecho Convexo / Convex Hull (Alcance Territorial)",
        ),
        horizontal_spacing=0.08,
    )

    cx, cy = city_poly.exterior.xy

    # --- SUBPLOT 1: VORONOI RECORTADO ---
    vor = Voronoi(pts)
    from src.geo_analysis import _voronoi_finite_polygons_2d

    regions, vertices = _voronoi_finite_polygons_2d(vor, radius=50.0)
    cell_polys = []
    areas = []
    for reg in regions:
        p = Polygon(vertices[reg]).intersection(city_poly)
        cell_polys.append(p)
        areas.append(p.area)

    max_a = max(areas) if areas else 1.0
    for p, area in zip(cell_polys, areas):
        if p.is_empty:
            continue
        px, py = p.exterior.xy
        # Destaca a maior célula em vermelho suave (vazio assistencial) e menores em verde/âmbar
        ratio = area / max_a
        fill = "rgba(239,68,68,0.38)" if ratio > 0.75 else ("rgba(245,158,11,0.32)" if ratio > 0.45 else "rgba(16,185,129,0.30)")
        fig.add_trace(
            go.Scatter(
                x=list(px),
                y=list(py),
                fill="toself",
                fillcolor=fill,
                line=dict(color="#334155", width=1.2),
                mode="lines",
                showlegend=False,
                hovertext=f"Célula Voronoi: {area:.1f} km²",
                hoverinfo="text",
            ),
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=list(cx), y=list(cy), mode="lines", line=dict(color="#0F172A", width=2.2), showlegend=False, hoverinfo="skip"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=pts[:, 0],
            y=pts[:, 1],
            mode="markers",
            marker=dict(size=9, color="#0284C7", line=dict(color="#FFFFFF", width=1.5)),
            name="UBS",
            hovertext="Posto / UBS",
            hoverinfo="text",
        ),
        row=1,
        col=1,
    )
    fig.add_annotation(
        x=8.0, y=7.8, text="Vazio assistencial<br>(célula grande)", showarrow=False,
        font=dict(size=10, color="#991B1B"), bgcolor="rgba(255,255,255,0.8)", row=1, col=1
    )

    # --- SUBPLOT 2: CONVEX HULL ---
    fig.add_trace(
        go.Scatter(
            x=list(cx),
            y=list(cy),
            fill="toself",
            fillcolor="rgba(148,163,184,0.16)",
            line=dict(color="#0F172A", width=2.2),
            mode="lines",
            name="Território Municipal",
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    hull = ConvexHull(pts)
    hv = np.append(hull.vertices, hull.vertices[0])
    hull_pct = Polygon(pts[hull.vertices]).area / city_poly.area * 100.0
    fig.add_trace(
        go.Scatter(
            x=pts[hv, 0],
            y=pts[hv, 1],
            fill="toself",
            fillcolor="rgba(2,132,199,0.28)",
            line=dict(color="#0369A1", width=2.2, dash="dash"),
            mode="lines",
            name="Fecho Convexo",
            hovertext=f"Fecho Convexo cobre {hull_pct:.0f}% do território",
            hoverinfo="text",
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=pts[:, 0],
            y=pts[:, 1],
            mode="markers",
            marker=dict(size=9, color="#0284C7", line=dict(color="#FFFFFF", width=1.5)),
            showlegend=False,
            hoverinfo="skip",
        ),
        row=1,
        col=2,
    )
    fig.add_annotation(
        x=7.8, y=2.5, text="Área externa ao fecho<br>(foco p/ unidade móvel)", showarrow=False,
        font=dict(size=10, color="#334155"), bgcolor="rgba(255,255,255,0.85)", row=1, col=2
    )

    for col_i in (1, 2):
        fig.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, row=1, col=col_i)
        fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False, scaleanchor=f"x{col_i if col_i>1 else ''}", row=1, col=col_i)

    fig.update_layout(
        template="plotly_white",
        height=340,
        margin=dict(t=45, b=15, l=15, r=15),
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
    )
    return fig


def create_capital_districts_folium_map(
    distritos_gdf,
    ubs_capital_df: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    highlight_district: str | None = None,
) -> folium.Map:
    """Mapa Folium interativo dos 96 distritos da Capital SP coloridos por indicador + camada de UBS."""
    m = folium.Map(
        location=[-23.565, -46.635],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    vals = pd.to_numeric(distritos_gdf[metric_col], errors="coerce")
    vmin = float(vals.quantile(0.05)) if vals.notna().any() else 0.0
    vmax = float(vals.quantile(0.95)) if vals.notna().any() else 100.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    # Escala verde -> amarelo -> vermelho (inverte para métricas onde maior é melhor)
    higher_is_better = metric_col in {"doses_por_1000_hab", "e2sfca_score", "e2sfca_score_sus", "pct_pop_ate_1km"}
    palette = ["#EF4444", "#F59E0B", "#10B981"] if higher_is_better else ["#10B981", "#F59E0B", "#EF4444"]
    colormap = cm.LinearColormap(colors=palette, vmin=vmin, vmax=vmax, caption=metric_label)
    colormap.add_to(m)

    dist_group = folium.FeatureGroup(name="96 Distritos Administrativos (GeoSampa)", show=True)
    for _, row in distritos_gdf.iterrows():
        val = row.get(metric_col)
        is_sel = highlight_district is not None and str(row["distrito"]) == highlight_district
        if pd.isna(val):
            fill_hex = "#7F1D1D" if metric_col == "hab_por_ubs" else "#94A3B8"
            val_str = "Sem UBS" if metric_col == "hab_por_ubs" else "—"
        else:
            clamped = min(max(float(val), vmin), vmax)
            fill_hex = colormap(clamped)
            if metric_col in {"e2sfca_score", "e2sfca_score_sus"}:
                val_str = f"{float(val):.3f}"
            elif metric_col in {"dist_media_ubs_km", "dist_p90_ubs_km"}:
                val_str = f"{float(val):.2f} km"
            else:
                val_str = f"{float(val):,.1f}"

        hab_ubs_str = f"{int(row['hab_por_ubs']):,}" if pd.notna(row.get("hab_por_ubs")) else "Sem UBS"
        e2_extra = ""
        if pd.notna(row.get("e2sfca_score")):
            e2_extra = (
                f"<br>E2SFCA (27k setores): {float(row['e2sfca_score']):.3f} UBS/10k "
                f"(SUS-dep: {float(row.get('e2sfca_score_sus', 0)):.3f}) | "
                f"Dist. média: {float(row.get('dist_media_ubs_km', 0)):.2f} km"
            )
        tooltip_html = (
            f"<b>{_esc(row.get('distrito'), 'Distrito')}</b> ({_esc(row.get('zona'), '—')} • Subpref. {_esc(row.get('subprefeitura'), '—')})<br>"
            f"<b>{_esc(metric_label)}:</b> {val_str}<br>"
            f"Pop. Est. 2026: {_safe_int(row.get('populacao_estimada_2026')):,} ({_safe_float(row.get('densidade_demografica')):,.0f} hab./km²)<br>"
            f"UBS SUS: {_safe_int(row.get('total_ubs'))} ({_safe_int(row.get('ubs_turno_noturno'))} noturnas) | Hab./UBS: {hab_ubs_str}<br>"
            f"Doses/mês: {_safe_int(row.get('doses_aplicadas_mes')):,} ({_safe_float(row.get('doses_por_1000_hab')):.1f}/1k hab.)<br>"
            f"Prioridade Distrital: {_safe_float(row.get('score_prioridade')):.1f}/100 ({_esc(row.get('faixa_prioridade'), '—')})"
            f"{e2_extra}"
        )

        folium.GeoJson(
            data=row.geometry.__geo_interface__,
            style_function=lambda _, c=fill_hex, sel=is_sel: {
                "fillColor": c,
                "color": "#0F172A" if sel else "#475569",
                "weight": 3.5 if sel else 1.0,
                "fillOpacity": 0.62 if sel else 0.45,
            },
            tooltip=tooltip_html,
        ).add_to(dist_group)
    dist_group.add_to(m)

    # Camada de UBS (diurnas vs noturnas)
    if not ubs_capital_df.empty:
        ubs_day = folium.FeatureGroup(name="UBS — Turno Diurno (CNES + GeoSampa)", show=True)
        ubs_night = folium.FeatureGroup(name="UBS — Turno Noturno / 24h", show=True)

        for _, u in ubs_capital_df.iterrows():
            is_night = bool(u.get("atende_noite", False))
            color = "#059669" if is_night else "#0284C7"
            badge = "Turno Estendido / 24h" if is_night else "Turno Diurno"
            doses_u = _safe_int(u.get("doses_aplicadas_mes"), 0)
            u_nome = _esc(u.get("nome_fantasia"), "UBS")
            u_dist = _esc(u.get("distrito"), "—")
            u_zona = _esc(u.get("zona"), "—")
            popup_html = f"""
            <div style="font-family: sans-serif; min-width: 240px; font-size: 12.5px;">
                <div style="font-weight: 700; color: #0F172A; margin-bottom: 4px;">{u_nome}</div>
                <span style="background: {color}; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px;">{badge}</span>
                <span style="background: #0F172A; color: white; padding: 2px 6px; border-radius: 4px; font-size: 11px; margin-left: 4px;">{doses_u:,} doses/mês</span>
                <hr style="margin: 6px 0; border: none; border-top: 1px solid #E2E8F0;">
                <b>Distrito:</b> {u_dist} ({u_zona})<br>
                <b>CNES:</b> {_esc(u.get('codigo_cnes'), '')}<br>
                <b>Bairro:</b> {_esc(u.get('bairro'), 'Não informado')}<br>
                <b>Turno:</b> {_esc(u.get('turno_atendimento'), 'Não informado')}<br>
                <b>Top vacinas:</b> {_esc(u.get('top_vacinas_resumo'), 'Sem registros no período')}
            </div>
            """
            marker = folium.CircleMarker(
                location=[float(u["latitude"]), float(u["longitude"])],
                radius=5.5 if is_night else 4.2,
                color="#FFFFFF",
                weight=1.0,
                fill=True,
                fill_color=color,
                fill_opacity=0.92,
                tooltip=f"{u_nome} ({u_dist}) | {doses_u:,} doses/mês",
                popup=folium.Popup(popup_html, max_width=310),
            )
            marker.add_to(ubs_night if is_night else ubs_day)

        ubs_day.add_to(m)
        ubs_night.add_to(m)

    # Se um distrito estiver destacado, foca nele com folga
    if highlight_district is not None:
        sub = distritos_gdf[distritos_gdf["distrito"] == highlight_district]
        if not sub.empty:
            minx, miny, maxx, maxy = sub.total_bounds
            m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(35, 35))

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def create_capital_zones_chart(distritos_df: pd.DataFrame) -> go.Figure:
    """Compara as 5 Zonas da Capital em Hab./UBS e Ritmo Vacinal (doses/1.000 hab.)."""
    from plotly.subplots import make_subplots

    if distritos_df.empty:
        return go.Figure()
    z = distritos_df.groupby("zona", as_index=False).agg(
        pop=("populacao_estimada_2026", "sum"),
        ubs=("total_ubs", "sum"),
        noturnas=("ubs_turno_noturno", "sum"),
        doses=("doses_aplicadas_mes", "sum"),
    )
    if z.empty:
        return go.Figure()
    z["hab_por_ubs"] = (z["pop"] / z["ubs"].clip(lower=1)).round(0)
    z["doses_por_1k"] = (z["doses"] / z["pop"].clip(lower=1) * 1000.0).round(1)
    z = z.sort_values("hab_por_ubs", ascending=False)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=z["zona"],
            y=z["hab_por_ubs"],
            name="Habitantes / UBS",
            marker_color="#0F766E",
            text=[f"{int(v):,}" for v in z["hab_por_ubs"]],
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=z["zona"],
            y=z["doses_por_1k"],
            name="Doses / 1.000 hab. (mês)",
            mode="lines+markers+text",
            text=[f"{v:.1f}" for v in z["doses_por_1k"]],
            textposition="top center",
            line=dict(color="#EA580C", width=3),
            marker=dict(size=10, color="#EA580C"),
        ),
        secondary_y=True,
    )
    fig.update_layout(
        title="Comparativo das 5 Zonas da Capital: Pressão por UBS × Ritmo Vacinal",
        template="plotly_white",
        height=390,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=35, l=40, r=40),
    )
    max_hab = max(float(z["hab_por_ubs"].max()), 1.0)
    max_doses = max(float(z["doses_por_1k"].max()), 1.0)
    fig.update_yaxes(title_text="Habitantes por UBS", secondary_y=False, range=[0, max_hab * 1.25])
    fig.update_yaxes(title_text="Doses / 1.000 hab.", secondary_y=True, range=[0, max_doses * 1.35])
    return fig


def create_capital_overload_scatter(distritos_df: pd.DataFrame) -> go.Figure:
    """Dispersão dos 96 distritos: Habitantes/UBS × Doses médias por UBS ativa (colorido por Zona)."""
    df = distritos_df.dropna(subset=["hab_por_ubs"]).copy()
    if df.empty:
        return go.Figure()
    zona_colors = {
        "Zona Leste": "#0284C7",
        "Zona Sul": "#059669",
        "Zona Norte": "#7C3AED",
        "Zona Oeste": "#EA580C",
        "Centro": "#DC2626",
    }

    fig = go.Figure()
    for zona, sub in df.groupby("zona"):
        fig.add_trace(
            go.Scatter(
                x=sub["hab_por_ubs"],
                y=sub["doses_por_ubs"],
                mode="markers",
                name=zona,
                marker=dict(
                    size=np.clip(np.sqrt(sub["populacao_estimada_2026"]) / 28.0, 7, 22),
                    color=zona_colors.get(zona, "#64748B"),
                    opacity=0.8,
                    line=dict(width=1, color="#FFFFFF"),
                ),
                text=sub["distrito"],
                customdata=np.stack(
                    [sub["populacao_estimada_2026"], sub["total_ubs"], sub["doses_por_1000_hab"]], axis=-1
                ),
                hovertemplate=(
                    "<b>%{text}</b> (" + str(zona) + ")<br>"
                    "Hab./UBS: %{x:,.0f}<br>"
                    "Doses/UBS ativa: %{y:,.0f}<br>"
                    "Pop. 2026: %{customdata[0]:,.0f} | UBS: %{customdata[1]:.0f}<br>"
                    "Doses/1k hab.: %{customdata[2]:.1f}<extra></extra>"
                ),
            )
        )

    med_x = float(df["hab_por_ubs"].median())
    med_y = float(df["doses_por_ubs"].median())
    fig.add_vline(x=med_x, line_dash="dash", line_color="#94A3B8", annotation_text=f"Mediana: {med_x:,.0f} hab./UBS")
    fig.add_hline(y=med_y, line_dash="dash", line_color="#94A3B8", annotation_text=f"Mediana: {med_y:,.0f} doses/UBS")

    fig.update_layout(
        title="Sobrecarga Real nos 96 Distritos: Habitantes/UBS × Carga de Doses por UBS Ativa",
        xaxis_title="Habitantes por UBS no distrito",
        yaxis_title="Média mensal de doses aplicadas por UBS ativa",
        template="plotly_white",
        height=430,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=40, l=45, r=20),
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


def create_lisa_cluster_map(
    gdf,
    lisa_df: pd.DataFrame,
    id_col: str,
    name_col: str,
    metric_col: str,
    metric_label: str,
    title: str,
    use_fdr: bool = False,
    simplify_tol: float = 0.004,
) -> go.Figure:
    """Mapa discreto de clusters espaciais LISA (Alto-Alto, Baixo-Baixo, Outliers e NS)."""
    import json
    from src.spatial_stats import LISA_CATEGORIES, LISA_COLOR_MAP

    cluster_col = "lisa_cluster_fdr" if use_fdr else "lisa_cluster"
    p_col = "p_fdr" if use_fdr else "p_sim"

    work = gdf.reset_index(drop=True).copy()
    work["_loc_id"] = work[id_col].astype(str)
    work["_cluster"] = lisa_df[cluster_col].values
    work["_p_val"] = lisa_df[p_col].values
    work["_local_i"] = lisa_df["local_i"].values
    work["_z_val"] = lisa_df["z_val"].values
    work["_z_lag"] = lisa_df["z_lag"].values

    geo_simp = work[["_loc_id", "geometry"]].copy()
    if simplify_tol > 0:
        geo_simp["geometry"] = geo_simp["geometry"].simplify(tolerance=simplify_tol, preserve_topology=True)
    geojson_dict = json.loads(geo_simp.to_json())

    fig = go.Figure()
    for cat in LISA_CATEGORIES:
        sub = work[work["_cluster"] == cat]
        if sub.empty:
            continue
        hover_text = [
            f"<b>{r[name_col]}</b><br>"
            f"Cluster LISA: <b>{cat}</b><br>"
            f"{metric_label}: {r[metric_col]:,.3f}<br>"
            f"Moran Local (Iᵢ): {r['_local_i']:+.3f} | p = {r['_p_val']:.4f}<br>"
            f"z = {r['_z_val']:+.2f} | Lag vizinhos (Wz) = {r['_z_lag']:+.2f}"
            if pd.notna(r[metric_col]) and pd.notna(r["_local_i"])
            else f"<b>{r[name_col]}</b><br>Cluster LISA: {cat}"
            for _, r in sub.iterrows()
        ]
        color = LISA_COLOR_MAP.get(cat, "#E2E8F0")
        fig.add_trace(
            go.Choropleth(
                geojson=geojson_dict,
                locations=sub["_loc_id"],
                featureidkey="properties._loc_id",
                z=[1] * len(sub),
                colorscale=[[0, color], [1, color]],
                showscale=False,
                name=f"{cat} ({len(sub)})",
                showlegend=True,
                marker_line_color="#FFFFFF",
                marker_line_width=0.4,
                text=hover_text,
                hoverinfo="text",
            )
        )

    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(
        title=title,
        margin=dict(l=0, r=0, t=48, b=0),
        height=490,
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.02, xanchor="center", x=0.5),
    )
    return fig


def create_moran_scatter_plot(
    gdf,
    lisa_df: pd.DataFrame,
    name_col: str,
    metric_label: str,
    moran_i: float,
    z_score: float,
    p_val: float,
    use_fdr: bool = False,
) -> go.Figure:
    """Diagrama de Dispersão de Moran (z vs. lag espacial Wz) colorido por cluster LISA."""
    from src.spatial_stats import LISA_CATEGORIES, LISA_COLOR_MAP

    cluster_col = "lisa_cluster_fdr" if use_fdr else "lisa_cluster"
    work = pd.DataFrame(
        {
            "nome": gdf[name_col].values,
            "z_val": lisa_df["z_val"].values,
            "z_lag": lisa_df["z_lag"].values,
            "p_sim": lisa_df["p_fdr" if use_fdr else "p_sim"].values,
            "cluster": lisa_df[cluster_col].values,
        }
    ).dropna(subset=["z_val", "z_lag"])

    fig = go.Figure()
    for cat in reversed(LISA_CATEGORIES):
        sub = work[work["cluster"] == cat]
        if sub.empty:
            continue
        is_sig = cat != "Não significativo"
        fig.add_trace(
            go.Scatter(
                x=sub["z_val"],
                y=sub["z_lag"],
                mode="markers",
                name=f"{cat} ({len(sub)})",
                marker=dict(
                    color=LISA_COLOR_MAP.get(cat, "#CBD5E1"),
                    size=8 if is_sig else 5.5,
                    opacity=0.9 if is_sig else 0.45,
                    line=dict(color="#FFFFFF", width=0.6) if is_sig else dict(width=0),
                ),
                text=[
                    f"<b>{r['nome']}</b><br>Cluster: {cat}<br>z = {r['z_val']:+.2f} | Wz = {r['z_lag']:+.2f}<br>p = {r['p_sim']:.4f}"
                    for _, r in sub.iterrows()
                ],
                hoverinfo="text",
            )
        )

    # Reta de regressão cuja inclinação é exatamente o Moran's I Global
    if not work.empty:
        xmin, xmax = float(work["z_val"].min()), float(work["z_val"].max())
        xs = np.linspace(xmin, xmax, 50)
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=moran_i * xs,
                mode="lines",
                name=f"Inclinação = Moran's I ({moran_i:+.3f})",
                line=dict(color="#0F172A", width=2.2, dash="dash"),
            )
        )

    fig.add_hline(y=0, line_color="#94A3B8", line_width=1)
    fig.add_vline(x=0, line_color="#94A3B8", line_width=1)
    fig.update_layout(
        title=f"Dispersão de Moran — {metric_label} (I = {moran_i:+.3f}, z = {z_score:+.2f}, p = {p_val:.4f})",
        xaxis_title=f"{metric_label} padronizado (z)",
        yaxis_title="Média padronizada dos vizinhos (Wz)",
        template="plotly_white",
        height=490,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5),
        margin=dict(t=55, b=75, l=50, r=20),
    )
    return fig


def create_ans_sus_comparison_chart(municipios_df: pd.DataFrame, top_n: int = 15) -> go.Figure:
    """Compara Hab./UBS bruto vs. Hab. Exclusivamente SUS-Dependentes/UBS (ANS) nos municípios mais pressionados."""
    df = municipios_df.dropna(subset=["hab_por_ubs", "hab_sus_por_ubs"]).copy()
    top = df.nlargest(top_n, "hab_por_ubs").sort_values("hab_sus_por_ubs", ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=top["municipio"],
            x=top["hab_por_ubs"],
            name="Bruto (Pop. Total / UBS)",
            orientation="h",
            marker_color="#CBD5E1",
            text=[f"{int(v):,}" for v in top["hab_por_ubs"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=top["municipio"],
            x=top["hab_sus_por_ubs"],
            name="Real SUS-Dependente (Ajustado ANS / UBS)",
            orientation="h",
            marker_color=["#DC2626" if v > 12_000 else "#0F766E" for v in top["hab_sus_por_ubs"]],
            text=[f"{int(v):,} ({p:.0f}% priv.)" for v, p in zip(top["hab_sus_por_ubs"], top["cobertura_privada_ans_pct"])],
            textposition="inside",
            insidetextanchor="end",
        )
    )
    fig.add_vline(
        x=12_000,
        line_dash="dash",
        line_color="#B91C1C",
        annotation_text="Teto MS (12.000 hab./UBS)",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Impacto da Saúde Suplementar (ANS) — Top {top_n} Municípios por Pressão Bruta",
        barmode="overlay",
        xaxis_title="Habitantes por UBS",
        template="plotly_white",
        height=490,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=65, b=40, l=150, r=55),
    )
    return fig


def create_capital_voronoi_folium_map(
    voronoi_gdf,
    ubs_capital_df: pd.DataFrame | None = None,
    metric_col: str = "populacao_voronoi_2026",
    metric_label: str = "População Residente na Célula Voronoi (Est. 2026)",
    highlight_district: str | None = None,
) -> folium.Map:
    """Mapa Folium das 489 células de Voronoi das UBS da Capital ponderadas por Setores Censitários IBGE 2022."""
    m = folium.Map(
        location=[-23.565, -46.635],
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
    )

    vals = pd.to_numeric(voronoi_gdf[metric_col], errors="coerce")
    vmin = float(vals.quantile(0.05)) if vals.notna().any() else 0.0
    vmax = float(vals.quantile(0.95)) if vals.notna().any() else 50_000.0
    if vmax <= vmin:
        vmax = vmin + 1.0

    palette = ["#10B981", "#F59E0B", "#DC2626"]
    colormap = cm.LinearColormap(colors=palette, vmin=vmin, vmax=vmax, caption=metric_label)
    colormap.add_to(m)

    vor_group = folium.FeatureGroup(name="Células de Voronoi Populacionais (IBGE 2022)", show=True)
    for _, row in voronoi_gdf.iterrows():
        val = row.get(metric_col)
        is_sel = highlight_district is not None and str(row.get("distrito", "")) == highlight_district
        if pd.isna(val):
            fill_hex = "#94A3B8"
            val_str = "—"
        else:
            clamped = min(max(float(val), vmin), vmax)
            fill_hex = colormap(clamped)
            val_str = f"{float(val):.2f} km" if "km" in metric_col else f"{int(round(float(val))):,}"

        tooltip_html = (
            f"<b>{_esc(row.get('nome_fantasia'), 'UBS')}</b> ({_esc(row.get('distrito'), '—')} • {_esc(row.get('zona'), '—')})<br>"
            f"<b>{_esc(metric_label)}:</b> {val_str}<br>"
            f"População Voronoi 2026: <b>{_safe_int(row.get('populacao_voronoi_2026')):,}</b> "
            f"(SUS-dep: {_safe_int(row.get('populacao_sus_voronoi')):,})<br>"
            f"Setores Censitários: {_safe_int(row.get('setores_censitarios'))} | "
            f"Área: {_safe_float(row.get('area_voronoi_km2')):.2f} km² (urbana: {_safe_float(row.get('area_urbana_km2')):.2f} km²)<br>"
            f"Dist. média do morador à UBS: {_safe_float(row.get('dist_media_morador_km')):.2f} km<br>"
            f"Doses/mês (PNI): {_safe_int(row.get('doses_aplicadas_mes')):,} ({_safe_float(row.get('doses_por_1000_hab_voronoi')):.1f}/1k hab. Voronoi)"
        )

        folium.GeoJson(
            data=row.geometry.__geo_interface__,
            style_function=lambda _, c=fill_hex, sel=is_sel: {
                "fillColor": c,
                "color": "#0F172A" if sel else "#334155",
                "weight": 2.4 if sel else 0.7,
                "fillOpacity": 0.65 if sel else 0.48,
            },
            tooltip=tooltip_html,
        ).add_to(vor_group)
    vor_group.add_to(m)

    if ubs_capital_df is not None and not ubs_capital_df.empty:
        pts_group = folium.FeatureGroup(name="Pontos das 492 UBS SUS", show=True)
        for _, u in ubs_capital_df.iterrows():
            is_night = bool(u.get("atende_noite", False))
            folium.CircleMarker(
                location=[float(u["latitude"]), float(u["longitude"])],
                radius=3.5 if is_night else 2.8,
                color="#FFFFFF",
                weight=0.7,
                fill=True,
                fill_color="#059669" if is_night else "#0F172A",
                fill_opacity=0.9,
                tooltip=f"{_esc(u.get('nome_fantasia'), 'UBS')} ({_esc(u.get('distrito'), '—')})",
            ).add_to(pts_group)
        pts_group.add_to(m)

    if highlight_district is not None:
        sub = voronoi_gdf[voronoi_gdf["distrito"] == highlight_district]
        if not sub.empty:
            minx, miny, maxx, maxy = sub.total_bounds
            m.fit_bounds([[miny, minx], [maxy, maxx]], padding=(30, 30))

    folium.LayerControl(collapsed=False).add_to(m)
    return m


def create_ipv_rank_uncertainty_chart(sens_mun: pd.DataFrame, top_n: int = 20, top_k: int = 20) -> go.Figure:
    """Intervalo P5–P95 do ranking IPV sob pesos perturbados (Monte Carlo) para o Top-N original."""
    prob_col = f"prob_top{top_k}"
    d = sens_mun.nsmallest(top_n, "rank_base").sort_values("rank_base", ascending=False)
    colors = [
        "#059669" if p >= 90 else ("#D97706" if p >= 60 else "#DC2626") for p in d[prob_col]
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=d["rank_mediana"],
            y=d["municipio"],
            mode="markers",
            marker=dict(color=colors, size=10, line=dict(color="white", width=1)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=d["rank_p95"] - d["rank_mediana"],
                arrayminus=d["rank_mediana"] - d["rank_p05"],
                color="#94A3B8",
                thickness=1.5,
                width=4,
            ),
            name="Ranking mediano (P5–P95)",
            customdata=np.stack([d["rank_base"], d["rank_p05"], d["rank_p95"], d[prob_col]], axis=1),
            hovertemplate=(
                "<b>%{y}</b><br>Ranking original: #%{customdata[0]:.0f}"
                "<br>Mediana simulada: #%{x:.0f}"
                "<br>Intervalo P5–P95: #%{customdata[1]:.0f} a #%{customdata[2]:.0f}"
                f"<br>P(Top {top_k}): " + "%{customdata[3]:.1f}%<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=d["rank_base"],
            y=d["municipio"],
            mode="markers",
            marker=dict(symbol="line-ns-open", size=14, color="#1E293B", line=dict(width=2)),
            name="Ranking original",
            hoverinfo="skip",
        )
    )
    fig.add_vline(x=top_k + 0.5, line_dash="dot", line_color="#DC2626", annotation_text=f"Corte Top {top_k}")
    fig.update_layout(
        title=f"Estabilidade do ranking IPV sob pesos perturbados — Top {top_n} original",
        xaxis=dict(title="Posição no ranking (1 = maior prioridade)", rangemode="tozero"),
        yaxis_title="",
        template="plotly_white",
        height=max(380, 24 * len(d) + 120),
        margin=dict(t=55, b=40, l=10, r=20),
        legend=dict(orientation="h", y=-0.12),
    )
    return fig


def create_mclp_folium_map(
    sites_df: pd.DataFrame,
    ubs_df: pd.DataFrame,
    districts_gdf,
    radius_m: float,
    uncovered_df: pd.DataFrame | None = None,
    scenario: str = "novas_salas",
) -> folium.Map:
    """Mapa dos locais escolhidos pelo MCLP com raio de cobertura, UBS atuais e setores descobertos."""
    # Centro e zoom fixos: fit_bounds falha quando o mapa é desenhado dentro de uma aba (st.tabs) oculta
    minx, miny, maxx, maxy = districts_gdf.to_crs("EPSG:4326").total_bounds
    fmap = folium.Map(
        location=[(miny + maxy) / 2 + 0.06, (minx + maxx) / 2],  # leve deslocamento ao norte: área urbana densa
        zoom_start=11,
        tiles="OpenStreetMap",
        control_scale=True,
        scrollWheelZoom=False,  # rolar a página não deve dar zoom no mapa
    )

    folium.GeoJson(
        districts_gdf[["distrito", "geometry"]],
        name="Distritos",
        style_function=lambda _: {"color": "#64748B", "weight": 0.7, "fillOpacity": 0.0},
        tooltip=folium.GeoJsonTooltip(fields=["distrito"], aliases=["Distrito:"]),
    ).add_to(fmap)

    if uncovered_df is not None and not uncovered_df.empty:
        layer = folium.FeatureGroup(name="Setores SUS-dependentes descobertos", show=True)
        for _, r in uncovered_df.iterrows():
            folium.CircleMarker(
                [r["latitude"], r["longitude"]],
                radius=1.6,
                color="#F59E0B",
                weight=0,
                fill=True,
                fill_opacity=0.55,
            ).add_to(layer)
        layer.add_to(fmap)

    ubs_layer = folium.FeatureGroup(name="UBS atuais", show=True)
    for _, u in ubs_df.iterrows():
        night = bool(u.get("atende_noite", False))
        folium.CircleMarker(
            [u["latitude"], u["longitude"]],
            radius=2.5,
            color="#1D4ED8" if night else "#94A3B8",
            weight=0,
            fill=True,
            fill_opacity=0.9,
            tooltip=f"{_esc(u.get('nome_fantasia'), 'UBS')}{' (noturno/24h)' if night else ''}",
        ).add_to(ubs_layer)
    ubs_layer.add_to(fmap)

    sites_layer = folium.FeatureGroup(name="Locais recomendados (MCLP)", show=True)
    for _, s in sites_df.iterrows():
        label = _esc(s.get("nome_fantasia"), "UBS") if scenario == "turno_estendido" else f"Nova sala #{int(s['ordem'])}"
        popup = (
            f"<b>#{int(s['ordem'])} — {label}</b><br>Distrito: {_esc(s.get('distrito'), '—')}<br>"
            f"Ganho: <b>{_safe_float(s.get('ganho_pop')):,.0f}</b> moradores SUS-dependentes".replace(",", ".")
        )
        folium.Circle(
            [s["latitude"], s["longitude"]],
            radius=radius_m,
            color="#DC2626",
            weight=1.5,
            fill=True,
            fill_opacity=0.10,
        ).add_to(sites_layer)
        folium.Marker(
            [s["latitude"], s["longitude"]],
            icon=folium.DivIcon(
                html=(
                    "<div style='background:#DC2626;color:white;border-radius:50%;width:22px;height:22px;"
                    "display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:700;"
                    f"border:2px solid white;box-shadow:0 0 3px rgba(0,0,0,.4)'>{int(s['ordem'])}</div>"
                ),
                icon_size=(22, 22),
                icon_anchor=(11, 11),
            ),
            popup=folium.Popup(popup, max_width=280),
        ).add_to(sites_layer)
    sites_layer.add_to(fmap)

    folium.LayerControl(collapsed=True).add_to(fmap)
    return fmap


def create_mclp_curve_chart(curva: pd.DataFrame, coberta_antes: float, demanda_total: float, p_sel: int) -> go.Figure:
    """Curva de retornos decrescentes: nº de locais × % da população SUS-dependente coberta."""
    denom = demanda_total if demanda_total > 0 else 1.0
    pct = (coberta_antes + curva["ganho_acumulado"]) / denom * 100
    pct0 = coberta_antes / denom * 100
    x = [0] + curva["p"].tolist()
    y = [pct0] + pct.tolist()
    marg = [None] + curva["ganho_acumulado"].diff().fillna(curva["ganho_acumulado"]).tolist()
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="lines+markers",
            line=dict(color="#0D9488", width=2.5),
            marker=dict(size=6),
            customdata=marg,
            hovertemplate="%{x} locais → %{y:.2f}% coberta<br>ganho do último: %{customdata:,.0f}<extra></extra>",
        )
    )
    if p_sel in x:
        fig.add_vline(x=p_sel, line_dash="dot", line_color="#DC2626", annotation_text=f"p = {p_sel}")
    fig.update_layout(
        title="Retornos decrescentes da cobertura",
        xaxis_title="Número de locais (p)",
        yaxis_title="% da pop. SUS-dependente coberta",
        template="plotly_white",
        height=340,
        margin=dict(t=50, b=40, l=10, r=20),
        separators=",.",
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
