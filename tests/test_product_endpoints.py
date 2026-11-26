"""
Product-level endpoint and service tests for AI FireGuard upgrades:
- Client basemap config (/api/config/client)
- Live dynamic hazards (/api/network?live=true)
- Nearest shelter triage (/api/evacuate-nearest)
- Location risk inspection (/api/location-risk)
- PWA manifest & service worker routes
"""

from fastapi.testclient import TestClient
from api.index import _fastapi_app as app
from api.services.routing import router_service

client = TestClient(app)


def test_client_config_endpoint():
    res = client.get("/api/config/client")
    assert res.status_code == 200
    data = res.json()
    assert "basemaps" in data
    assert {"voyager", "dark", "light"}.issubset(data["basemaps"].keys())


def test_network_with_live_dynamic_hazards():
    res = client.get("/api/network?live=true")
    assert res.status_code == 200
    data = res.json()
    assert len(data["nodes"]) == 19
    assert len(data["edges"]) == 27
    assert "dynamic_hazards" in data
    assert len(data["dynamic_hazards"]) == 27


def test_evacuate_nearest_shelter_triage():
    # Coordinates near Ramnagar
    res = client.post("/api/evacuate-nearest", json={
        "lat": 29.3956,
        "lon": 79.1264,
        "blocked_edges": [],
        "use_live_hotspots": False
    })
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["source_node"]["id"] == "RAMNAGAR"
    assert 1 <= len(data["shelters"]) <= 3
    # Verify ranked by ascending cumulative risk_cost
    risk_costs = [s["risk_cost"] for s in data["shelters"]]
    assert risk_costs == sorted(risk_costs)


def test_dynamic_hazard_boost_from_hotspot():
    hotspots = [{"lat": 30.12, "lon": 78.44, "frp": 50.0, "confidence": "High"}]
    dyn = router_service.compute_dynamic_edge_hazards(hotspots)
    assert dyn["e_rsh_dev"] >= 0.88


def test_location_risk_endpoint():
    res = client.get("/api/location-risk?lat=30.1033&lon=78.2948")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "success"
    assert 0.0 <= data["prediction"]["risk_score"] <= 1.0
    assert "weather" in data
    assert "nearby_hotspots_15km" in data


def test_pwa_assets_served():
    assert client.get("/manifest.json").status_code == 200
    assert client.get("/sw.js").status_code == 200


def test_geocode_local_hub_and_coordinates():
    res_hub = client.get("/api/geocode?q=Rishikesh")
    assert res_hub.status_code == 200
    assert res_hub.json()["nearest_hub"]["id"] == "RISHIKESH"

    res_coord = client.get("/api/geocode?q=30.25, 78.60")
    assert res_coord.status_code == 200
    assert res_coord.json()["location"]["source"] == "coordinates"


def test_evacuate_auto_single_location():
    res = client.post("/api/evacuate-auto", json={
        "query": "Ramnagar",
        "blocked_edges": [],
        "use_live_hotspots": False
    })
    assert res.status_code == 200
    data = res.json()
    assert data["success"] is True
    assert data["nearest_hub"]["id"] == "RAMNAGAR"
    assert data["selected_shelter"]["target_node_id"]
    assert data["route_data"]["safest_route"]["total_distance_km"] > 0
    assert len(data["alternatives"]) >= 1

    # Off-node coordinates anywhere in Uttarakhand
    res_off = client.post("/api/evacuate-auto", json={
        "query": "30.25, 78.60",
        "blocked_edges": [],
        "use_live_hotspots": False
    })
    assert res_off.status_code == 200
    data_off = res_off.json()
    assert data_off["success"] is True
    assert data_off["snapped_distance_km"] > 0

