"""Smoke-test the extracted release using existing Python environments."""
from tempfile import TemporaryDirectory
from pathlib import Path
from zipfile import ZipFile
import os
import subprocess
import sys

with TemporaryDirectory() as tmp:
    with ZipFile('CardioSense.zip') as z:
        z.extractall(tmp)
    ml=Path('.venv-ml/Scripts/python.exe').resolve()
    env=dict(os.environ, DATABASE_URL='sqlite:///./local-test.db', ML_PYTHON=str(ml))
    def run(*args):
        subprocess.run([sys.executable,*args],cwd=tmp,check=True,env=env,timeout=100)
    run('-m','alembic','upgrade','head')
    run('-c',"""
from backend.main import app
from fastapi.testclient import TestClient
c=TestClient(app,headers={'X-CardioSense':'1'})
assert c.get('/record').status_code==200
assert c.get('/api/v1/health').json()['ok']
data=c.get('/api/v1/research').json()
assert len(data['samples'])==32
response=c.post('/api/v1/research/a0002/predict')
assert response.status_code==200,response.text
print(response.json())
""")
