"""
Dashboard router - serves the web UI.
"""

from __future__ import annotations

import os

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["dashboard"])

TEMPLATES_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "dashboard", "templates")


@router.get("/", response_class=HTMLResponse)
@router.get("/dashboard", response_class=HTMLResponse)
async def dashboard(request: Request):
    """Serve the main dashboard page."""
    template_path = os.path.join(TEMPLATES_DIR, "index.html")
    if os.path.exists(template_path):
        with open(template_path, "r") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Survivalence Dashboard</h1><p>Template not found.</p>")


@router.get("/incidents", response_class=HTMLResponse)
async def incidents_page(request: Request):
    """Serve the incidents replay page."""
    template_path = os.path.join(TEMPLATES_DIR, "incidents.html")
    if os.path.exists(template_path):
        with open(template_path, "r") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="<h1>Incidents</h1>")
