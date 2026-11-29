# Final results

All tables: [`tables.md`](tables.md) (CSV versions next to it). Regenerate with
`python scripts/make_tables.py --results results --out final_results`.

## Setup behind the numbers

- **Training data.** LibriSpeech 960 h, two-speaker mixtures made on the fly (full overlap, sources at -33 to -25 dBFS), 4 epochs of 50,000 examples = 12,500 steps of 16 examples. Mixtures are at most 24.48 s for a fixed 5 s enrollment and 19.48 s for random 1-10 s enrollment. The enrollment is another utterance of the target speaker with a random crop, drawn anew each epoch.
- **Model.** Whisper-small. LoRA rank 32 (alpha 64, dropout 0.05) on the query, key, value and output projections of every attention block in encoder and decoder: 7.1M trainable parameters. Learning rate 3e-4 (new parameters) and 1e-5 (pretrained weights under full fine-tuning), 500 warmup steps, cosine decay, weight decay 0.01, bf16. Input: [enrollment | 0.5 s silence | mixture] within the 30 s window.
- **Model selection.** TS-WER on 500 Libri2Mix dev examples (5 s enrollment) every 1,000 steps; the best checkpoint is tested.
- **Variants.** x-vector baseline: WavLM-base-plus-sv embedding (512-d), projected and added to the convolutional front-end output. WavLM front-end: WavLM-base-plus reads [enrollment | mixture], its enrollment frames are dropped, a weighted sum of all layers replaces Whisper's convolutional front-end; Whisper and WavLM's transformer layers are fine-tuned, while WavLM's convolutional feature encoder stays frozen; its matched control fully fine-tunes Whisper with the audio prefix. Augmentation: noise (WHAM! training set, 0-20 dB SNR) and reverberation (training rooms), each with probability 0.5, on the mixture only, or also on the enrollment with the same room or an independently drawn room. Three-speaker training: 30% of training mixtures have three speakers. AMI fine-tuning: starts from the main model, 2 epochs on the AMI training sessions, learning rate 1e-4, selected on AMI dev.
- **Test sets.** Libri2Mix test (3,000 mixtures, 6,000 target examples), Libri3Mix test (3,000 mixtures, 9,000 targets), AMI test (16 sessions, one distant microphone, windows of at most 24.5 s around each speaker's words, 2,676 targets; 1,779 have both a same-session and an other-session enrollment of at least 5 s). Test speakers, noise and rooms are never seen in training.
- **Decoding and scoring.** Greedy decoding, English. TS-WER after Whisper's English text normalizer. Selection accuracy: the output is closer (lower WER) to the enrolled speaker's reference than to every other speaker's, counted on examples with at least two speakers.
- **DiCoW.** Released v3.2 checkpoint (Whisper large-v3-turbo) with oracle diarization masks, run on 1,000 Libri2Mix test examples and on all AMI test windows. Its training data includes Libri2Mix and AMI.
- **Context cost.** Plain Whisper-small on the 87 LibriSpeech test-clean chapters (up to 5 minutes each), decoded in windows of whole utterances up to 30 s or 24.5 s. The 28 utterances longer than 24.2 s (1.2%) are left out of both conditions, so both decode the same 274 minutes of speech.

## Reading the comparisons

- Each model was trained once (seed 0). Intervals cover test-set sampling, not training runs.
- The tests ran on two machines (column `ran on`). The same model scored up to 0.3 points apart on Libri2Mix/Libri3Mix and up to 1 point apart on AMI between them. A difference between systems from different machines needs to be larger than that.
- In `comparisons`, `clear = yes` means the paired 95% interval excludes 0.
- The context-cost table lists two windowing methods. With fixed cuts a filled 30 s window ends inside speech, and Whisper drops that last stretch (22% deletions at 30 s), so only the whole-utterance rows measure the cost of the shorter window.
