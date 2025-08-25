from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .routes import router, set_ready
from .startup import warm_all

def create_app() -> FastAPI:
    app = FastAPI(title="Semantic Cache API", version="0.3.0")

    # Dev-friendly CORS; tighten in prod if needed
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], allow_credentials=True,
        allow_methods=["*"], allow_headers=["*"],
    )

    app.include_router(router)

    @app.on_event("startup")
    def _startup():
        ok = warm_all()
        set_ready(ok)

    return app

app = create_app()