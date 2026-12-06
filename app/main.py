import threading
import webbrowser
import uvicorn

#uv run python -m app.main

if __name__ == '__main__':
    threading.Timer(1.5, webbrowser.open, args = ["http://localhost:8001"]).start()
    uvicorn.run("app.web.server:app", port = 8001)
