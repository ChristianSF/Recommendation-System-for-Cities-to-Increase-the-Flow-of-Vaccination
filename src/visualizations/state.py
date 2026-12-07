"""Gráficos e mapas do Panorama Estadual (645 municípios) e da página inicial."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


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
