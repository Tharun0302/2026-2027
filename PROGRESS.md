# CardioSense
- [x] Capture, preview and graph in Chromium with a simulated microphone
- [x] Quality gates and synthetic cycle detection at 60, 75, 90 and 100 BPM
- [x] Account isolation, history, comparison and reports
- [x] Import PhysioNet, train and evaluate four research configurations
- [x] Local CardioBot and emergency guidance
- [x] Desktop and narrow browser verification, Windows handover and example walkthrough
- [x] Verify clip bytes, timestamped raw extrema, export and browser waveforms for distinct inputs
- [x] Compare cycle estimates on 2,833 annotated development recordings. See docs/RESEARCH.md
- [x] Add live band-limited monitoring, input warnings and steady mains hum suppression
- [x] Verify microphone selection, 24-bit capture, filtered listening and offset-hum tests with simulated input and research recordings
- [x] Train with 1,612 additional CirCor recordings and verify saved ensemble predictions against both test confusion matrices
- [x] Fine-tune the CNN, train two networks with phase annotations and compare the five-network ensemble on the same 392 source A recordings
- [ ] Hardware validation on an actual phone, including trusted HTTPS
- [ ] Optional external checks on MySQL 8 and Google Colab

These checks cover a research prototype only. See docs/RESEARCH.md for limitations.
