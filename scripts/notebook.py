"""Embed only the research code for a portable Colab notebook."""

from pathlib import Path
import json

files = [
    "backend/__init__.py",
    "backend/signal_processing.py",
    "backend/cycles.py",
    "ml/requirements.in",
    "ml/__init__.py",
    "ml/import_data.py",
    "ml/acoustics.py",
    "ml/cohort.py",
    "ml/train.py",
    "ml/calibrate.py",
    "ml/phase_data.py",
    "ml/finetune.py",
    "ml/evaluate_phase.py",
    "ml/predict.py",
    "scripts/download.py",
    "scripts/circor.py",
]
source = {path: Path(path).read_text(encoding="utf-8") for path in files}
cells = []


def add(code, markdown=False):
    cell = dict(
        cell_type="markdown" if markdown else "code",
        metadata={},
        source=code.splitlines(True),
    )
    if not markdown:
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add(
    """# CardioSense research lab
Run these cells in order in a fresh Colab CPU runtime. This exercise downloads the [PhysioNet 2016 challenge](https://physionet.org/content/challenge-2016/1.0.0/) public archives under the Open Data Commons Attribution License 1.0. Cite Liu et al. (2016), DOI 10.1088/0967-3334/37/12/2181, and PhysioNet. Use only the released recordings here. Results are exploratory, with sources A and B held out for testing and validation respectively. Patient independence is unverified. No personal audio is needed.""",
    True,
)
add(
    "from pathlib import Path\nimport subprocess\nsource="
    + repr(source)
    + """
for name,content in source.items():
    p=Path(name)
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(content,encoding='utf-8')
def run(*args):
    subprocess.run(args,check=True)
run('python','-m','pip','install','-q','uv')
run('uv','venv','--python','3.11','.lab')
py='.lab/bin/python'
run('uv','pip','install','--python',py,'-r','ml/requirements.in','requests')
"""
)
add(
    "Training also uses selected [CirCor DigiScope 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) recordings by Oliveira et al. (2022), DOI 10.13026/tshs-mw03, under Open Data Commons Attribution License 1.0. See docs/RESEARCH.md for inclusion criteria.",
    True,
)
add(
    "run(py,'scripts/download.py')\nrun(py,'-m','ml.import_data')\nrun(py,'scripts/circor.py')"
)
add("""import json
run(py,'-m','ml.train')
report=json.loads(Path('models/evaluation.json').read_text())
if set(report['components'][report['selected']]) <= {'cnn','cnn-gru'}:
    run(py,'-m','ml.calibrate')
print(Path('models/evaluation.json').read_text())""")
add("""import shutil
run(py,'-m','ml.phase_data')
run(py,'-m','ml.finetune')
run(py,'-m','ml.evaluate_phase')
for name in ('phase-spectrum.keras','phase-dynamic.keras','adapted.keras','eligible.npy','evaluation.json'):
    shutil.copy2(Path('data/phase-models')/name, Path('models')/name)
print(Path('models/evaluation.json').read_text())
run(py,'-m','ml.predict')""")
add("""import shutil
from google.colab import files
files.download(shutil.make_archive('cardiosense-models','zip','.', 'models'))""")
add(
    "Extract the zip in the project root. Keep evaluation.json, eligible.npy, the numerical parameters and the trained Keras files together. Use only public study recordings for this exercise.",
    True,
)
notebook = dict(
    cells=cells,
    metadata=dict(kernelspec=dict(name="python3", display_name="Python 3")),
    nbformat=4,
    nbformat_minor=4,
)
for c in cells:
    if c["cell_type"] == "code":
        compile("".join(c["source"]), "cell", "exec")
Path("ml/CardioSense.ipynb").write_text(
    json.dumps(notebook, indent=1), encoding="utf-8"
)
