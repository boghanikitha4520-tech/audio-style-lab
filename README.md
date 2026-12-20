# Audio Style Lab

A reproducible Python experiment: can a classifier distinguish three **synthetic audio styles** from simple waveform measurements? The classes are ambient, percussion, and plucked. It does not identify real songs or commercial music genres.

## Pipeline

1. Generate 81 original WAV clips from sound templates.
2. Keep related variants together in the train/test split: 54 training clips and 27 held-out clips.
3. Extract five waveform features and scale them using training statistics only.
4. Classify with five nearest neighbors and compare with a majority-class baseline.
5. Produce a confusion matrix, a prediction CSV, and an HTML report with playable example audio.

## Run locally

With Python 3.12, open a terminal in the project folder and run:

```powershell
python audio_style_lab.py
```

Open `results/report.html` in your browser from the local folder. Keep the `clips` and `results` folders together so the audio players can locate the WAV files. The report and sample clips are included. There are no third-party Python dependencies.

To run the automated tests:

```powershell
python -m unittest -v
```

## Results and limitations

On the included synthetic split, the classifier got **27 of 27** predictions right, versus **9 of 27** for the majority-class baseline. This measures performance only on the generated audio, whose styles have different sound patterns by design. It does not show real-world genre accuracy. A next step would be to test on appropriately licensed recordings, with artists or recording sources kept separate across training and test sets.
