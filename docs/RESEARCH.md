# Research protocol and measured results

## Version 4 results

The current [five-network ensemble](evaluation.json) adds two models trained to recognize cardiac phases and one fine-tuned CNN. The two original neural networks and their training-only scaler are unchanged. We reused the same 3,726 training recordings. No new study uploads entered training.

| Evaluation group | Correct | Accuracy | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Version 3](evaluation-v3.json), source A | 254/392 | 64.8% | 66.3% | 62.7% | 69.8% | 0.727 |
| Version 4, source A | 282/392 | 71.9% | 69.8% | 75.0% | 64.7% | 0.755 |
| Version 4, source A passing the demo gate | 155/219 | 70.8% | 72.7% | 66.7% | 78.7% | 0.775 |
| Version 4, source B used for tuning | 140/368 | 38.0% | 57.7% | 90.4% | 25.1% | 0.739 |

On A the classifier correctly labeled 207 abnormal and 75 normal recordings. It missed 69 abnormal clips and raised 41 false alarms, a gain of 34 detections at the cost of 6 more false alarms. A constant abnormal prediction gets 70.4% accuracy and 50% balanced accuracy on A. On B, where 295 of 368 recordings are normal, the model flagged 221 normal clips incorrectly. Performance depends heavily on the recording source and class proportions. A has been used for earlier project comparisons, so these are exploratory results. Independent clinical and phone validation remain outstanding.

### How the ensemble was trained

The training pipeline aligns hand-corrected CinC states and CirCor timing annotations to 20 ms frame steps. Unannotated intervals and reflected padding contribute no phase loss. Two dilated temporal CNNs learn four states (S1, systole, S2 and diastole) and the recording label jointly. One uses 13 centered features, the other also uses 13 relative log-power features with gain and spectral tilt augmentation. For the third model we froze the original CNN's early layers and batch normalization statistics, then fine-tuned later layers with added spectral noise and simulated changes in microphone response. At inference only audio is supplied. Each model averages its window predictions, then the ensemble averages the five scores.

We chose each checkpoint by recording-level validation ROC-AUC on B. Of five candidate combinations, we preferred the largest within 0.01 of the highest validation AUC. The five-model mean also had the highest validation AUC. We increased the validation sensitivity target from 85% to 90% to prioritize fewer misses. The highest threshold retaining at least 90% of B positives was 0.13268. Scores are uncalibrated. The evaluation script saves its choice before scoring A and reports both all SQI 1 recordings and the subset that passed the timing gate.

## Data and attribution

This demo contains a subset of the [PhysioNet / Computing in Cardiology Challenge 2016, version 1.0.0](https://physionet.org/content/challenge-2016/1.0.0/) database by Liu and colleagues. It is made available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Preserve attribution and the license notice when sharing. Cite Liu et al., Physiological Measurement 37, 2181–2213 (2016), [doi 10.1088/0967-3334/37/12/2181](https://doi.org/10.1088/0967-3334/37/12/2181), and Goldberger et al., Circulation 101 (2000), [PhysioNet](https://doi.org/10.1161/01.CIR.101.23.e215).

The official training.zip contains six source folders with 3,240 WAVs. We checked file names against REFERENCE.csv, validated 2 kHz mono audio, checked for identical decoded samples and used [updated classification and quality annotations](https://physionet.org/files/challenge-2016/1.0.0/annotations/updated/). The original reference is kept in the local manifest. Official -1 means normal and +1 abnormal. SQI 0 indicates unsure quality. We excluded 87 source E records missing updated labels. The import records exclusions in data/audit.json. There were 3,153 remaining recordings. No synthetic examples were used in training.

## Reproduce on Windows

From the project root after the two environment setups in README, run these commands. The included demonstration subset is insufficient for training. Always import the full dataset first. A new run writes new artifacts to models, so keep a copy of previous results if needed.

~~~powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts\fetch.ps1
# As an alternative for unreliable downloads, use .\.venv\Scripts\python.exe scripts\download.py
.\.venv\Scripts\python.exe -m ml.import_data
.\.venv-ml\Scripts\python.exe scripts\circor.py
.\.venv-ml\Scripts\python.exe -m ml.train
.\.venv-ml\Scripts\python.exe -m ml.phase_data
.\.venv-ml\Scripts\python.exe -m ml.finetune
.\.venv-ml\Scripts\python.exe -m ml.evaluate_phase
.\.venv-ml\Scripts\python.exe -m scripts.check_classifier data/phase-models
Copy-Item -LiteralPath data/phase-models/phase-spectrum.keras,data/phase-models/phase-dynamic.keras,data/phase-models/adapted.keras,data/phase-models/eligible.npy,data/phase-models/evaluation.json -Destination models
.\.venv-ml\Scripts\python.exe -m ml.predict a0002
~~~

The expected folders are data/training-a through data/training-f, plus data/annotations/updated/training-*/REFERENCE_withSQI.csv. The training script reads data/manifest.json and data/circor-1.0.3.zip. Use `ml.train --primary-only --dest data/primary-control` for the comparison without CirCor. The separate threshold adjustment in ml.calibrate applies to neural models only. For Colab, open ml/CardioSense.ipynb and run in order. It embeds the research source and downloads only the public archives. Extract the exported models directory into a project with the same manifest. Reload the research page. Windows training and saved-weight prediction were run here. The notebook cells were syntax checked only.

## Splits, features and evaluation

No reliable common patient mapping was supplied with the downloaded challenge archives. Before windowing we assigned sources C, D, E and F to training (2,254), B to validation (490), and A to testing (409). No recording crosses partitions. Patient independence is unverified. These are our splits of the released training archive. The hidden challenge test set was never used. If a verified data/patients.csv with columns key,patient and globally unique patient identifiers is present, import uses reproducible grouped 70/15/15 splits instead. Rebuild models and reevaluate after changing splits.

We excluded the 279 SQI-unsure samples from supervised fitting and scoring. Counts with SQI 1 were 2,114 train, 368 validation and 392 test. The original rate heuristic independently rejected 2,278 of 3,153 recordings at training time. The UI now uses the updated cycle detector described below and also skips predictions when cycle quality fails. Its eligible examples are a restricted subset. Test scores below cover all SQI 1 test recordings to avoid hiding classification errors on difficult rhythms.

The shared pcg-1.1 pipeline resamples to 2,000 Hz with anti-aliasing. It checks one-second spectral blocks for strong, phase-stable mains tones at 50 and 60 Hz. A candidate must dominate neighboring frequencies and stay close to its median complex coefficient in at least 80% of blocks. We subtract the fitted sinusoid before filtering. A fourth-order zero-phase 20–400 Hz Butterworth filter attenuates low-frequency motion and high-frequency noise. A synthetic filter test preserved an 80 Hz tone and attenuated 7 and 780 Hz signals. Filtering can discard useful information. The site preserves original capture for local playback and offers an independent retention choice. Chart traces use signed peaks in aligned time bins for display.

The raw chart uses the original decoded mono sample rate before the 2 kHz analysis step. Each trace keeps minimum and maximum amplitudes with their actual sample times in chronological order. Fixed amplitude scale allows direct comparisons of quiet and loud sounds. The CSV contains the plotted extrema. These are display samples rather than a lossless audio export. Sessions saved in the older format retain their earlier graphs.

## Cycle timing benchmark

The cycles-2.0 detector checks the smoothed energy envelope in overlapping windows up to 10 seconds long. Autocorrelation suggests possible repeat intervals. Independent first-sound, second-sound and next-first-sound matches must support those intervals. Overlapping or disputed assignments are excluded. Signal checks include clipping, low energy, DC offset, repeated tones, competing rates and possible double counting. Matching cycles must cover at least 56% of the recording. BPM is 60 divided by the median matched interval in seconds. Markers are candidates. Rhythmic noncardiac sounds can still fool the detector and genuine sounds can be rejected.

After importing the complete training and annotation archives, run this command from the project root.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_rate hum
~~~

We included all 2,833 manifest recordings lasting 6–60 seconds with at least four complete annotated cycles. Each reference rate was 60 divided by the median interval between consecutive hand-corrected S1 starts in unbroken S1, systole, S2, diastole, S1 sequences. The app has no access to these timings during analysis. The benchmark script reads annotations separately to score results.

| Detector | Estimates | Withheld | Within 5 BPM | Mean absolute error on estimates |
| --- | ---: | ---: | ---: | ---: |
| [Original](rate-baseline.json) | 862 | 1,971 | 862 | 0.57 BPM |
| [Updated](rate-current.json) | 1,716 | 1,117 | 1,716 | 0.63 BPM |

The [hum suppression rerun](rate-hum.json) preserved these aggregate results. Tests with steady 50 Hz and 60 Hz contamination preserved the synthetic 75 BPM rate and left short transient tones alone. These measurements describe development data used for tuning. An [intermediate revision](rate-revision.json) had a double-rate error, which prompted stricter checks for weak secondary sounds at high rates. The original [windowing experiment](rate-candidate.json) was too conservative. Results measure agreement with recording-level timing references. They do not establish individual event accuracy, reliability on phone microphones, performance on unrelated noise, or clinical validity. No disease inference uses BPM.

## Recording and playback

The browser's **Check placement** uses a rolling six seconds of 20 ms energy measurements from the microphone. It checks for clipping, weak or steady signals, isolated impacts and repeated short/long spacings across at least three cycles covering 55% of the window. A gap in the preview resets the timing check. The cue cannot identify the sound source. The recorded clip begins separately and the server computes BPM and candidate sound labels independently.

The Record page uses `pcg-recording-1.2` for both microphone and uploaded clips. It shares the 2 kHz resampling, 20–400 Hz filter and cycle checks above. Research inference still uses the original `pcg-1.1` preprocessing used in training.

The recorder estimates mains offsets up to ±0.2 Hz from the phase slope across one-second blocks. Only a strong, stable fundamental permits checks for its second and third harmonics. Each candidate must independently meet spectral and phase checks. Weak support in a block or a very quiet 100 ms interval vetoes subtraction to avoid adding a tone during a dropout. Rapidly varying hum, rubbing and speech can remain audible.

Filtered playback uses all the filtered samples, resampled to 8 kHz for a mono 16-bit WAV. One gain for the whole clip limits peaks to half scale and allows up to 64× amplification on usable clips. Rejected clips receive no boost. The gain never enters the detector. The temporary WAV is returned only when requested during analysis and excluded from stored graphs. Downloads are under the user's control.

The following stress test used the same 2,833 development recordings as above. For each contaminated copy we scaled the input to a standard deviation of 0.006, then added a cosine of amplitude 0.014 at 49.92 Hz for odd recording IDs or 59.98 Hz for even IDs, plus a sine of amplitude 0.006 at twice that frequency. Both processors received identical copies.

| Input and processor | Estimates | Withheld | Within 5 BPM | Mean absolute error on estimates |
| --- | ---: | ---: | ---: | ---: |
| [Original audio, recording processor](rate-recording.json) | 1,716 | 1,117 | 1,716 | 0.63 BPM |
| [Added hum, previous processor](rate-current-added-hum.json) | 0 | 2,833 | 0 | Unavailable |
| [Added hum, recording processor](rate-recording-added-hum.json) | 1,467 | 1,366 | 1,467 | 0.63 BPM |

This deliberately strong, frequency-stable interference tests the hum filter under controlled conditions. These results cannot predict performance on a physical phone. The same recordings have been used for development. Event timing on real microphones still needs independent verification.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_rate --recording
.\.venv\Scripts\python.exe -m scripts.benchmark_rate --add-hum
.\.venv\Scripts\python.exe -m scripts.benchmark_rate --recording --add-hum
~~~

## Additional training recordings

The [CirCor DigiScope Phonocardiogram Dataset 1.0.3](https://physionet.org/content/circor-heart-sound/1.0.3/) by Oliveira et al. (2022), [DOI 10.13026/tshs-mw03](https://doi.org/10.13026/tshs-mw03), is available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Cite the [original publication](https://doi.org/10.1109/JBHI.2021.3137048) and PhysioNet. The project archive contains trained parameters. Download CirCor separately to retrain.

CirCor's clinical outcome reflects multiple sources of information. Murmur annotations describe the sounds. To limit conflicting labels we used recordings from normal-outcome subjects with absent murmurs and abnormal-outcome subjects with a present murmur at the recorded location. We required at least five seconds in annotated cycle states. The pipeline checks the archive and consumed file hashes, resamples to 2 kHz and checks for duplicate decoded waveforms. There were 1,254 additional normal and 358 additional abnormal recordings. All went into training. Selection favors clearer examples, multiple sites can belong to the same subject, and the two studies have different populations and label definitions.

## Version 3 classification experiment

Version 3 trains on 3,726 recordings with the supplement, or 2,114 in the primary-only comparison. The same 368 validation and 392 test recordings are kept separate before extracting windows. Only the training split determines scaling, class and source weights. The models receive waveforms without patient metadata, annotation timings or BPM.

Each 50 ms frame advances 20 ms. A 256-point transform gives 13 frequency bands covering 20–400 Hz. Energy is normalized against the recording's 95th percentile. Up to six windows of 250 frames cover the clip, with reflection padding for short clips. The residual temporal CNN uses log power and its deviation from each window's median. A second network uses only the centered channels and a bidirectional GRU. Training uses noise, dropout, source and class balancing, and inverse window-count weights. The seed is 42. Each network restores its highest recording-level validation ROC-AUC within 18 epochs with patience five. Window scores are averaged. The SVM and Extra Trees models use band statistics, correlations, burst contrast and periodicity.

| Expanded training candidate | Validation ROC-AUC | Source A test ROC-AUC |
| --- | ---: | ---: |
| SVM | 0.529 | 0.639 |
| Extra Trees | 0.513 | 0.623 |
| Residual CNN | 0.717 | 0.718 |
| CNN with GRU | 0.707 | 0.715 |
| Mean of four models | 0.679 | 0.708 |
| Mean of neural networks | 0.730 | 0.727 |
| Mean of SVM and trees | 0.522 | 0.632 |

The two-network mean had the highest validation ROC-AUC. The initial threshold maximized validation balanced accuracy minus 0.1 times the absolute gap between sensitivity and specificity. It missed 177 abnormal test clips. After seeing this result we chose to prioritize fewer misses. The revised threshold is the highest score retaining at least 85% of validation positives, 0.14316. Scores are uncalibrated. This gave 86.3% validation sensitivity and only 34.9% validation specificity. The same rule produced different performance on source A. **The test comparison is exploratory** because the target changed after inspecting the first test result and these sources have been reused during development.

| Source A, all 392 SQI 1 clips | Accuracy | Balanced accuracy | Sensitivity | Specificity | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Previous CNN + BiLSTM](evaluation-v2.json) | 47.4% | 57.9% | 32.2% | 83.6% | 0.578 |
| [Primary-only CNN + GRU](evaluation-primary.json) | 57.1% | 62.8% | 48.9% | 76.7% | 0.681 |
| [Expanded, initial threshold](evaluation-expanded.json) | 51.5% | 62.3% | 35.9% | 88.8% | 0.727 |
| [Expanded, revised threshold](evaluation-v3.json) | 64.8% | 66.3% | 62.7% | 69.8% | 0.727 |

There were 173 true positives, 103 false negatives, 81 true negatives and 35 false positives. The positive class is abnormal. F1 was 0.715. Source A has 276 abnormal examples, so a constant abnormal prediction would score 70.4% accuracy and 50% balanced accuracy. The selected model improves balanced accuracy but falls below that raw accuracy baseline. These data do not establish screening performance.

The demo's cycle gate accepted 219 of the 392 test recordings. On this subset the classifier detected only 73 of 144 abnormal recordings and correctly labeled 62 of 75 normal ones. The study upload runs the same acoustic quality checks but has no external SQI label. It processes explicitly consented de-identified research files temporarily. It does not retain them or use them in training. The personal Record workflow remains separate. Neither phone performance nor clinical validity has been established.
