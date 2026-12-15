# data

`sample_texts.csv` has 24 short texts on four topics (brain, speech, cooking, sport). Scripts 03 and 07 use it by default.

Put your own files here (CSV or Excel). They are ignored by git, so they stay on your computer.

Your file needs one column with the text. For training (script 04) or probing (script 05) it also needs a column with the label. Example:

| text | label |
|---|---|
| The recording was clean and easy to analyse. | good |
| Too much noise, the signal was lost. | bad |
