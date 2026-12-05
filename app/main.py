import asyncio

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.core.database import Base, engine
from app.core.schema_migrations import ensure_sqlite_columns

from app.models.user import User
from app.models.face_sample import FaceSample
from app.models.recognition_log import RecognitionLog
from app.models.command_log import CommandLog

from app.api.users import router as users_router
from app.api.auth import router as auth_router
from app.api.commands import router as commands_router
from app.api.admin import router as admin_router
from app.api.log_chat import router as log_chat_router
from app.ws.device_ws import router as ws_router
from app.ws.edge_ws import router as edge_ws_router
from app.services.rc_lease_service import rc_leases

app = FastAPI()

Base.metadata.create_all(bind=engine)
ensure_sqlite_columns(engine)

app.include_router(users_router)
app.include_router(auth_router)
app.include_router(commands_router)
app.include_router(admin_router)
app.include_router(log_chat_router)
app.include_router(ws_router)
app.include_router(edge_ws_router)
app.mount("/static", StaticFiles(directory="app/static"), name="static")


async def rc_lease_sweeper():
    while True:
        rc_leases.sweep_expired()
        await asyncio.sleep(1.0)


@app.on_event("startup")
async def startup_event():
    rc_leases.startup()
    app.state.rc_lease_sweeper = asyncio.create_task(rc_lease_sweeper())


@app.on_event("shutdown")
async def shutdown_event():
    task = getattr(app.state, "rc_lease_sweeper", None)
    if task is not None:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    rc_leases.shutdown()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/logs")
def log_dashboard():
    return FileResponse("app/static/logs/index.html")


@app.get("/admin")
def admin_console():
    return FileResponse("app/static/admin/index.html")
