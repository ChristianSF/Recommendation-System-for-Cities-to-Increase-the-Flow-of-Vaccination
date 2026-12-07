"""Gráficos e mapas da Capital SP (96 distritos, Voronoi e MCLP)."""

from __future__ import annotations

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.visualizations._common import _esc, _safe_float, _safe_int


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
