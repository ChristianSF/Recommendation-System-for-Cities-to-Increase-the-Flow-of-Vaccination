"""Visualizações interativas com Folium (mapas geoespaciais) e Plotly (gráficos analíticos).

Organizadas por tema; todas as funções continuam importáveis via `from src.visualizations import ...`.
"""

from __future__ import annotations

from src.visualizations.state import (
    create_methodology_demo_figure,
    create_sp_choropleth_map,
    create_correlation_heatmap,
    create_lisa_cluster_map,
    create_moran_scatter_plot,
    create_ans_sus_comparison_chart,
    create_ipv_rank_uncertainty_chart,
)
from src.visualizations.city import (
    create_city_folium_map,
    create_peer_comparison_chart,
    create_vaccines_chart,
    create_efficiency_quadrant_chart,
    create_epidemiological_comparison_chart,
    create_ipv_pillars_chart,
    create_city_history_timeline_chart,
    create_city_age_history_chart,
    create_age_pyramid_chart,
    create_age_vaccination_rate_chart,
)
from src.visualizations.ubs import (
    create_ubs_workload_chart,
    create_ubs_vaccines_chart,
    create_ubs_history_chart,
    create_ubs_detail_folium_map,
    create_ubs_age_history_chart,
    create_ubs_city_benchmark_chart,
)
from src.visualizations.capital import (
    create_capital_districts_folium_map,
    create_capital_zones_chart,
    create_capital_overload_scatter,
    create_capital_voronoi_folium_map,
    create_mclp_folium_map,
    create_mclp_curve_chart,
)

__all__ = [
    "create_age_pyramid_chart",
    "create_age_vaccination_rate_chart",
    "create_ans_sus_comparison_chart",
    "create_capital_districts_folium_map",
    "create_capital_overload_scatter",
    "create_capital_voronoi_folium_map",
    "create_capital_zones_chart",
    "create_city_age_history_chart",
    "create_city_folium_map",
    "create_city_history_timeline_chart",
    "create_correlation_heatmap",
    "create_efficiency_quadrant_chart",
    "create_epidemiological_comparison_chart",
    "create_ipv_pillars_chart",
    "create_ipv_rank_uncertainty_chart",
    "create_lisa_cluster_map",
    "create_mclp_curve_chart",
    "create_mclp_folium_map",
    "create_methodology_demo_figure",
    "create_moran_scatter_plot",
    "create_peer_comparison_chart",
    "create_sp_choropleth_map",
    "create_ubs_age_history_chart",
    "create_ubs_city_benchmark_chart",
    "create_ubs_detail_folium_map",
    "create_ubs_history_chart",
    "create_ubs_vaccines_chart",
    "create_ubs_workload_chart",
    "create_vaccines_chart",
]
