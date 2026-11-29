# DermaAI Next.js Workspace Migration

## Architecture

Next.js is the browser-facing application. A FastAPI adapter exposes the existing Python authentication, prediction, persistence, metrics, and model-card services. The adapter does not create another account database or reimplement model inference. SQLite, trained artifacts, calibration, and authorization remain in the Python application.

Run the services from the repository root in two terminals:

```powershell
python scripts/run_api.py
```

```powershell
cd frontend
npm run dev
```

The default browser URL is `http://localhost:3000`; the Python API listens on `http://127.0.0.1:8000`. Configure `DERMAAI_API_ORIGIN` on the Next.js server when the API is elsewhere. Set `DERMAAI_API_HOST` and `DERMAAI_API_PORT` to adjust the Python bind address and port. For a deployed environment, set `DERMAAI_ENV=production`, `DERMAAI_COOKIE_SECURE=true`, and `DERMAAI_ALLOWED_ORIGINS` to the exact public Next.js origins. Keep SQLite and model artifacts on the Python host.

## Streamlit to Next.js feature inventory

| Existing Streamlit behavior | Next.js implementation |
|---|---|
| Password verification, registration, lockout, demo roles, opaque DB-backed sessions | `/login` calls `/api/auth/*`; FastAPI reuses `UserRepository` and sets an HttpOnly session cookie |
| Role-dependent page availability and track selection | `/workspace` is server protected; Python `/api/workspace` returns allowed tracks; the client shows Doctor or Reviewer sections |
| Upload validation, QualityGate, preprocessing, `PredictionService`, calibrated probabilities and `DecisionPolicy` | Upload & Triage / Inference Lab POSTs the original image to `/api/predictions/analyze`; Python runs the actual existing service |
| Doctor triage explanation and optional explicit-consent persistence | API uses the existing plain-language summary helper; analysis is saved only after explicit consent |
| Reviewer telemetry, decision trace and ensemble breakdown | Returned from the real prediction service and shown to the Reviewer |
| Reviewer four-track comparison | Reviewer-only `/api/predictions/compare` runs each available existing track on the same image |
| Doctor-owned case history; reviewer cross-case queue, search, filters, priority order and CSV export | `/api/cases*` passes the authenticated `UserRecord` to `HistoryManager`; frontend provides filters, paging, detail, image, export, notes, adjudication, and authorized deletion |
| Dataset-level OOF metrics, confusion matrix, class metrics, curves, calibration and reviewer audit analytics | `/api/metrics` loads the existing evaluation artifacts and repository analytics; UI labels their dataset-level scope |
| Track model card, bundle metadata and existing Markdown documentation | `/api/model-card` returns the configured track’s actual card/report/bundle metadata |

The service does not alter the Streamlit application, model training, SQLite schema, or stored records. Both interfaces use the same configured persistence database. Existing Streamlit users and saved cases therefore remain in that database.

## Security and deployment notes

- Session tokens remain in HttpOnly, SameSite=Lax cookies, and are resolved/revoked by the existing user repository. The Next.js proxy keeps them same-origin and does not expose them to client JavaScript.
- Mutating API requests require an allow-listed browser `Origin`; configure exact public origins in `DERMAAI_ALLOWED_ORIGINS`. Use TLS and secure cookies in production.
- Each protected API operation resolves the current user server-side. History and deletion are delegated to the existing ownership/role checks.
- Unconsented analysis results are held in process memory for up to 15 minutes under a random token bound to the authenticated user. `scripts/run_api.py` runs a single worker. A multi-worker deployment must replace this cache with a shared, expiring store or keep a single API worker; do not enable multiple workers with the in-process cache.
- The API does not add distributed rate limiting. Existing account lockout applies to password login. Reverse-proxy rate limits and operational monitoring are still needed for public deployment.
- Demo accounts are shared accounts; data saved under them is visible to users of the same demo role.
- Visual RAG metadata is exposed using the existing DINOv2 embedding and HAM10000 index. Reference thumbnails are returned only when the matching image files are installed in a configured dataset image directory; the index alone in this checkout does not include those images.
- No browser automation dependency is installed in this repository/environment, so responsive UI was checked by the CSS breakpoints and production build, not by an interactive browser session.

## Verification

Run frontend checks in `frontend/`:

```powershell
npm run lint
npm run build
```

Run Python tests in the repository root:

```powershell
python -m pytest
```

`tests/test_api.py` creates temporary SQLite databases and isolated image-storage directories. It does not open the configured user database.
