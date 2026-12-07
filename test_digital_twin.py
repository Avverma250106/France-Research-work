import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from fastapi import WebSocketDisconnect
from sim import server as sim_server


def test_root_route_serves_digital_twin():
    response = asyncio.run(sim_server.index())

    assert Path(response.path) == sim_server.STATIC / "twin.html"


def test_twin_route_remains_an_alias_for_the_digital_twin():
    response = asyncio.run(sim_server.digital_twin())

    assert Path(response.path) == sim_server.STATIC / "twin.html"


def test_digital_twin_has_no_navigation_back_to_retired_dashboard():
    page = (sim_server.STATIC / "twin.html").read_text(encoding="utf-8")

    assert 'href="/">← Original dashboard</a>' not in page


def test_digital_twin_exposes_only_mappo_strategy():
    page = (sim_server.STATIC / "twin.html").read_text(encoding="utf-8")

    assert '<option value="mappo">MAPPO</option>' in page
    assert "proportional" not in page.lower()
    retired_page = (sim_server.STATIC / "index.html").read_text(encoding="utf-8")
    assert "value=\"proportional\"" not in retired_page


def test_digital_twin_uses_professional_labels_and_preserves_methodology_disclosure():
    page = (sim_server.STATIC / "twin.html").read_text(encoding="utf-8")
    script = (sim_server.STATIC / "twin.js").read_text(encoding="utf-8")

    assert "About this simulation" in page
    assert "modelled research scenarios" in page
    assert "not measurements from real Paris assets" in page
    assert "Solar generation" in page
    assert "Wind generation" in page
    assert "Grid substation" in page
    assert "Distribution feeder" in page
    assert "Planned next-hour allocation" in page
    assert "Completed energy allocation" in page
    assert "GRID CAPACITY / HOUR" in page
    assert "Available grid capacity" in page
    assert "Current grid load" in page
    assert "Renewable generation" in page
    assert "Renewable energy utilized" in page
    assert "Total station demand" in page
    assert "Energy served" in page
    assert "Unserved demand" in page
    assert "Charging network utilization" in page
    assert "Synthetic" not in page
    assert 'id="infrastructure-toggle"' in page
    assert "twin-infrastructure-generation" in script
    assert "completedStatus.available === true" in script
    assert '"Paris urban network"' in script
    assert '"Charging network"' in script
    assert '"Demand model"' in script
    assert '"Connected road network"' in script


def test_connection_status_waits_for_current_socket_synchronization():
    script = (sim_server.STATIC / "twin.js").read_text(encoding="utf-8")

    assert "const connectionLabels = {" in script
    assert "indicator.dataset.state = status;" in script
    assert "badge.dataset.state = status;" in script
    assert "state.initializationReceived" in script
    assert "state.positionFrameReceived" in script
    assert "(!state.hourlySyncRequired || state.hourFrameReceived)" in script
    assert "Last synchronized metrics are stale." in script
    assert 'setConnectionState(state.hasEverConnected' in script
    assert 'if (!movingVehicle || ["charging", "queued"].includes(movingVehicle.state)) return;' in script


def test_websocket_hello_exposes_initial_completed_status(monkeypatch):
    class Socket:
        def __init__(self):
            self.messages = []

        async def accept(self):
            pass

        async def send_text(self, message):
            self.messages.append(json.loads(message))
            raise WebSocketDisconnect(code=1000)

    engine = SimpleNamespace(
        sites=[],
        stations=[],
        geography={},
        mappo=SimpleNamespace(station_ids=()),
        routed=False,
        allocation_strategy="mappo",
        completed_status={
            "available": False,
            "state": "waiting",
            "strategy": "mappo",
            "time_step": None,
        },
        last_frame=None,
    )
    monkeypatch.setitem(sim_server.state, "engine", engine)
    monkeypatch.setitem(
        sim_server.state, "model", SimpleNamespace(data_source="test")
    )
    monkeypatch.setitem(sim_server.state, "clients", set())
    socket = Socket()

    asyncio.run(sim_server.ws_endpoint(socket))

    assert socket.messages[0]["type"] == "hello"
    assert socket.messages[0]["completed_status"] == engine.completed_status
