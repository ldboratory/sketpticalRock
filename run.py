import uvicorn

from app.utils.logger import setup_logging

if __name__ == "__main__":
    setup_logging()
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
