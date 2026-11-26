"""
Risk-Aware Safe Evacuation Routing Engine for AI FireGuard.
Uses NetworkX to implement Dijkstra / A* algorithms on a risk-weighted graph.
Demonstrates: 'The shortest route is not necessarily the safest route.'
Supports dynamic road blockages and multi-criteria route evaluation.
"""

import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
import networkx as nx

from api.config import DATA_DIR, SAFE_DESTINATIONS

ROAD_NETWORK_FILE = DATA_DIR / "road_network.json"


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers between two WGS84 coordinates."""
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _point_to_segment_km(
    plat: float, plon: float,
    alat: float, alon: float,
    blat: float, blon: float
) -> float:
    """Approximate minimum distance in km from point P to segment AB."""
    cos_lat = math.cos(math.radians((alat + blat) / 2.0))
    ax, ay = alon * cos_lat, alat
    bx, by = blon * cos_lat, blat
    px, py = plon * cos_lat, plat
    dx, dy = bx - ax, by - ay
    denom = dx * dx + dy * dy
    t = 0.0 if denom == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
    proj_lon = (ax + t * dx) / (cos_lat or 1.0)
    proj_lat = ay + t * dy
    return haversine_km(plat, plon, proj_lat, proj_lon)

class RiskAwareRouter:
    def __init__(self, risk_multiplier: float = 6.0):
        self.risk_multiplier = risk_multiplier
        self.network_data = self._load_network_data()
        self.nodes_dict = {n["id"]: n for n in self.network_data.get("nodes", [])}
        self.edges_list = self.network_data.get("edges", [])

    def _load_network_data(self) -> Dict[str, Any]:
        if ROAD_NETWORK_FILE.exists():
            with open(ROAD_NETWORK_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        return {"nodes": [], "edges": []}

    def get_network_overview(self) -> Dict[str, Any]:
        """Returns nodes, edges, and designated safe shelter locations."""
        return {
            "region": "Uttarakhand, India",
            "nodes": list(self.nodes_dict.values()),
            "edges": self.edges_list,
            "shelters": SAFE_DESTINATIONS
        }

    def find_nearest_node(self, lat: float, lon: float) -> Tuple[Dict[str, Any], float]:
        """Snaps a coordinate to the nearest road network node and returns (node, distance_km)."""
        best_node = None
        best_dist = float("inf")
        for node in self.nodes_dict.values():
            d = haversine_km(lat, lon, node["lat"], node["lon"])
            if d < best_dist:
                best_dist = d
                best_node = node
        if best_node is None:
            raise ValueError("Road network has no nodes.")
        return best_node, round(best_dist, 2)

    def compute_dynamic_edge_hazards(
        self,
        hotspots: List[Dict[str, Any]],
        corridor_radius_km: float = 5.0
    ) -> Dict[str, float]:
        """
        Computes per-edge hazard scores by combining static base_hazard with proximity
        and Fire Radiative Power (FRP) of active satellite hotspots within 5 km of the road.
        """
        dynamic: Dict[str, float] = {}
        for edge in self.edges_list:
            edge_id = edge["id"]
            base_h = float(edge.get("base_hazard", 0.1))
            u_node = self.nodes_dict.get(edge["u"])
            v_node = self.nodes_dict.get(edge["v"])
            if not u_node or not v_node or not hotspots:
                dynamic[edge_id] = round(base_h, 3)
                continue

            peak_pressure = 0.0
            nearby_count = 0
            for h in hotspots:
                dist = _point_to_segment_km(
                    h["lat"], h["lon"],
                    u_node["lat"], u_node["lon"],
                    v_node["lat"], v_node["lon"]
                )
                if dist <= corridor_radius_km:
                    nearby_count += 1
                    proximity_weight = 1.0 - (dist / corridor_radius_km)
                    frp_factor = min(1.0, math.sqrt(max(0.5, float(h.get("frp", 2.0)))) / 12.0)
                    peak_pressure = max(peak_pressure, proximity_weight * (0.25 + 0.45 * frp_factor))

            density_boost = min(0.25, nearby_count * 0.03)
            combined = min(0.98, max(base_h, base_h + peak_pressure * 0.65 + density_boost))
            dynamic[edge_id] = round(combined, 3)
        return dynamic

    def build_graph(
        self,
        blocked_edges: Optional[List[str]] = None,
        active_hotspot_weight: float = 1.0,
        dynamic_hazards: Optional[Dict[str, float]] = None
    ) -> nx.Graph:
        """
        Builds a NetworkX graph with two edge attributes:
        1. 'length': pure road distance in km
        2. 'risk_adjusted_weight': distance * (1 + alpha * hazard)
        """
        blocked_set = set(blocked_edges or [])
        G = nx.Graph()

        # Add nodes
        for node_id, node_info in self.nodes_dict.items():
            G.add_node(node_id, **node_info)

        # Add edges
        for edge in self.edges_list:
            edge_id = edge["id"]
            if edge_id in blocked_set:
                # Segment is impassable due to active roadblock / tree fall
                continue

            u = edge["u"]
            v = edge["v"]
            dist = float(edge["distance_km"])
            raw_hazard = dynamic_hazards.get(edge_id, edge.get("base_hazard", 0.1)) if dynamic_hazards else edge.get("base_hazard", 0.1)
            hazard = float(raw_hazard) * active_hotspot_weight

            # Risk-aware cost formula:
            # Mild penalty for low hazard, steep non-linear avoidance for active fire corridors
            fire_penalty = self.risk_multiplier * (hazard ** 1.5)
            if hazard >= 0.65:
                fire_penalty += 25.0 * (hazard ** 2)
            elif hazard >= 0.45:
                fire_penalty += 8.0 * (hazard ** 2)
            risk_cost = dist * (1.0 + fire_penalty)

            G.add_edge(
                u, v,
                id=edge_id,
                length=dist,
                hazard=hazard,
                weight=risk_cost,
                road_name=edge.get("road_name", "Local Route")
            )

        return G

    def compute_evacuation_routes(
        self,
        source_id: str,
        target_id: str,
        blocked_edges: Optional[List[str]] = None,
        risk_multiplier: Optional[float] = None,
        dynamic_hazards: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        """
        Computes both:
        1. Direct / Shortest route (minimizes geometric distance only)
        2. AI Risk-Aware Safest route (minimizes distance penalized by fire hazard)
        """
        if risk_multiplier is not None:
            self.risk_multiplier = risk_multiplier

        if source_id not in self.nodes_dict:
            raise ValueError(f"Unknown starting location: {source_id}")
        if target_id not in self.nodes_dict:
            raise ValueError(f"Unknown destination location: {target_id}")

        G = self.build_graph(blocked_edges=blocked_edges, dynamic_hazards=dynamic_hazards)

        if not nx.has_path(G, source_id, target_id):
            return {
                "success": False,
                "error": f"No traversable road corridor between {self.nodes_dict[source_id]['name']} and {self.nodes_dict[target_id]['name']} with current road blockages."
            }

        # 1. Pure Shortest Path (distance only)
        shortest_path_nodes = nx.shortest_path(G, source=source_id, target=target_id, weight="length")
        shortest_summary = self._summarize_path(G, shortest_path_nodes, "Shortest Route (Distance Priority)")

        # 2. Safest Path (risk-weighted Dijkstra)
        safest_path_nodes = nx.shortest_path(G, source=source_id, target=target_id, weight="weight")
        safest_summary = self._summarize_path(G, safest_path_nodes, "Safest Route (AI Risk-Aware)")

        # Comparison metrics proving synopsis thesis
        risk_reduction = 0.0
        if shortest_summary["average_hazard"] > 0:
            diff = shortest_summary["average_hazard"] - safest_summary["average_hazard"]
            risk_reduction = round(max(0.0, (diff / shortest_summary["average_hazard"]) * 100), 1)

        is_different = shortest_path_nodes != safest_path_nodes

        return {
            "success": True,
            "source": self.nodes_dict[source_id],
            "destination": self.nodes_dict[target_id],
            "shortest_route": shortest_summary,
            "safest_route": safest_summary,
            "comparison": {
                "paths_are_identical": not is_different,
                "distance_difference_km": round(safest_summary["total_distance_km"] - shortest_summary["total_distance_km"], 1),
                "hazard_exposure_reduction_pct": risk_reduction,
                "thesis_verified": is_different and (safest_summary["average_hazard"] < shortest_summary["average_hazard"]),
                "recommendation": (
                    "Safest AI Detour strongly recommended: bypasses severe active fire hazard zone."
                    if is_different and safest_summary["average_hazard"] < shortest_summary["average_hazard"]
                    else "Direct corridor is clear of critical fire hazards; standard shortest route is safe."
                )
            },
            "active_blocked_edges": blocked_edges or []
        }

    def _summarize_path(self, G: nx.Graph, path_nodes: List[str], label: str) -> Dict[str, Any]:
        """Summarizes waypoints, distance, and fire hazard along a node sequence."""
        total_dist = 0.0
        total_hazard_weighted = 0.0
        segments = []
        coordinates = []

        for i in range(len(path_nodes)):
            node_id = path_nodes[i]
            node_info = self.nodes_dict[node_id]
            coordinates.append([node_info["lat"], node_info["lon"]])

            if i < len(path_nodes) - 1:
                next_id = path_nodes[i + 1]
                edge_data = G[node_id][next_id]
                seg_len = edge_data["length"]
                seg_hazard = edge_data["hazard"]
                total_dist += seg_len
                total_hazard_weighted += seg_hazard * seg_len

                segments.append({
                    "from_node": self.nodes_dict[node_id]["name"],
                    "to_node": self.nodes_dict[next_id]["name"],
                    "edge_id": edge_data["id"],
                    "distance_km": seg_len,
                    "hazard_level": round(seg_hazard, 2),
                    "road_name": edge_data["road_name"]
                })

        avg_hazard = round(total_hazard_weighted / total_dist, 2) if total_dist > 0 else 0.0
        
        # Qualitative Safety Score
        if avg_hazard < 0.25:
            safety_rating = "High Safety (Minimal Fire Threat)"
            badge_color = "#10b981"
        elif avg_hazard < 0.55:
            safety_rating = "Moderate Safety (Low-to-Mid Exposure)"
            badge_color = "#f59e0b"
        else:
            safety_rating = "Hazardous (Direct Fire Zone Exposure)"
            badge_color = "#ef4444"

        return {
            "label": label,
            "path_nodes": path_nodes,
            "path_names": [self.nodes_dict[nid]["name"] for nid in path_nodes],
            "total_distance_km": round(total_dist, 1),
            "estimated_travel_minutes": int(round((total_dist / 40.0) * 60)), # Average 40km/h hill road speed
            "average_hazard": avg_hazard,
            "safety_rating": safety_rating,
            "badge_color": badge_color,
            "coordinates": coordinates,
            "segments": segments
        }

    def find_safest_shelters(
        self,
        source_id: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        blocked_edges: Optional[List[str]] = None,
        dynamic_hazards: Optional[Dict[str, float]] = None,
        top_k: int = 6
    ) -> Dict[str, Any]:
        """
        Snaps GPS coordinates (if provided) to the nearest road node and ranks
        reachable designated safe shelters by cumulative risk-weighted travel cost,
        so nearby safe shelters are preferred over cross-state detours.
        """
        snapped_distance_km = 0.0
        if source_id is None:
            if lat is None or lon is None:
                raise ValueError("Either source_id or (lat, lon) must be provided.")
            nearest_node, snapped_distance_km = self.find_nearest_node(lat, lon)
            source_id = nearest_node["id"]
        elif source_id not in self.nodes_dict:
            raise ValueError(f"Unknown starting location: {source_id}")

        G = self.build_graph(blocked_edges=blocked_edges, dynamic_hazards=dynamic_hazards)

        ranked: List[Dict[str, Any]] = []
        for shelter in SAFE_DESTINATIONS:
            shelter_node, _ = self.find_nearest_node(shelter["lat"], shelter["lon"])
            target_id = shelter_node["id"]
            if target_id == source_id:
                continue
            if not nx.has_path(G, source_id, target_id):
                continue

            safest_nodes = nx.shortest_path(G, source=source_id, target=target_id, weight="weight")
            shortest_nodes = nx.shortest_path(G, source=source_id, target=target_id, weight="length")
            risk_cost = nx.path_weight(G, safest_nodes, weight="weight")
            summary = self._summarize_path(G, safest_nodes, f"Evacuation to {shelter['name']}")
            shortest_summary = self._summarize_path(G, shortest_nodes, f"Shortest to {shelter['name']}")
            ranked.append({
                "shelter_id": shelter["id"],
                "target_node_id": target_id,
                "name": shelter["name"],
                "type": shelter["type"],
                "capacity": shelter["capacity"],
                "risk_cost": round(risk_cost, 2),
                "average_hazard": summary["average_hazard"],
                "total_distance_km": summary["total_distance_km"],
                "shortest_distance_km": shortest_summary["total_distance_km"],
                "estimated_travel_minutes": summary["estimated_travel_minutes"],
                "safety_rating": summary["safety_rating"],
                "badge_color": summary["badge_color"],
                "path_names": summary["path_names"],
                "route": summary,
                "shortest_route": shortest_summary
            })

        ranked.sort(key=lambda item: (item["risk_cost"], item["estimated_travel_minutes"], -item["capacity"]))

        return {
            "success": len(ranked) > 0,
            "source_node": self.nodes_dict[source_id],
            "snapped_distance_km": snapped_distance_km,
            "shelters": ranked[:top_k],
            "error": None if ranked else "No reachable safe shelters with current road blockages."
        }


router_service = RiskAwareRouter()
