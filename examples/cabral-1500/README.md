# Example: Cabral, 1500 (English demo)

`cabral-1500.mp4` (14 s, 1280x720, English narration): the fleet leaves
Lisbon, crosses the Atlantic and sights Brazil.

To reproduce it:

```bash
./setup.sh                # fonts + Natural Earth data into assets/
# narration: any voice works; the demo used edge-tts:
pip install edge-tts
python3 -m edge_tts --voice en-US-GuyNeural --rate=-8% --file script.txt --write-media vo.mp3
python3 ../../scripts/render.py story.py --jobs 2
```

`script.txt` holds the four sentences, `story.py` places the camera and the
elements of each beat. Edit positions and re-render to feel the workflow.
