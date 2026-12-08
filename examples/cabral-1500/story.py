"""cabral-1500: 4-beat example story (the voyage of Cabral), English demo.

One beat per script line. Times ("t") are seconds after the beat starts.
Camera: (lon, lat, zoom) where zoom = view pixels per degree.
"""

CONFIG = {
    "script": "script.txt",          # one sentence per line, matches the VO
    "voice": "vo.wav",               # narration (wav/mp3)
    "geo": "assets/geo",             # Natural Earth geojson folder (run setup.sh)
    "fonts": {
        "serif": "assets/fonts/caslon.ttf",
        "italic": "assets/fonts/caslon_i.ttf",
        "marker": "assets/fonts/marker.ttf",
        "type": "assets/fonts/elite.ttf",
        "black": "assets/fonts/anton.ttf",
    },
    "window": (-50.0, 10.0, -40.0, 45.0),   # lon0, lon1, lat0, lat1
    "ppd": 34,
    "size": (1280, 720),
    "fps": 30,
    "music": True,
    "music_style": "warm",
    "bpm": 88,
    "music_level": 0.30,
    "sfx_gain": 1.0,
    "sway": 1.0,
    "crf": 23,
    "out": "cabral-1500.mp4",
    # geographic names baked into the map (sea | region | city)
    "map_labels": [
        {"text": "Atlantic Ocean", "lon": -27.0, "lat": 22.0, "kind": "sea",
         "size": 30},
        {"text": "Iberia", "lon": -4.5, "lat": 40.0, "kind": "region",
         "size": 24},
        {"text": "Africa", "lon": 3.0, "lat": 5.0, "kind": "region",
         "size": 24},
        {"text": "Brazil", "lon": -46.0, "lat": -10.0, "kind": "region",
         "size": 24},
        {"text": "Lisbon", "lon": -9.14, "lat": 38.72, "kind": "city",
         "size": 30},
    ],
}

BEATS = [
    # 1 - "April, 1500." wide over the Atlantic
    {"cam": (-22.0, 5.0, 24.0),
     "elements": [
         {"kind": "card", "text": "April, 1500.", "tag": "FIG. 01",
          "t": 0.1},
     ]},
    # 2 - "Thirteen Portuguese ships cross the Atlantic."
    {"cam": (-18.0, 6.0, 30.0),
     "elements": [
         {"kind": "card", "text": "Thirteen ships.", "tag": "FIG. 02",
          "t": 0.05},
         {"kind": "route", "pts": [(-9.1, 38.7), (-25.0, 20.0), (-33.0, 0.0),
                                   (-38.5, -16.4)], "t": 0.1, "dur": 2.6},
         {"kind": "prop", "prop": "caravel", "at": (-20.5, -3.5), "size": 300,
          "rot": -5, "t": 0.3},
     ]},
    # 3 - "Cabral's fleet had sailed from Lisbon."
    {"cam": (-9.6, 38.7, 64.0),
     "elements": [
         {"kind": "fill", "countries": ["Portugal"], "t": 0.1},
         {"kind": "card", "text": "From Lisbon.", "tag": "FIG. 03", "t": 0.05},
         {"kind": "label", "text": "Cabral", "at": (-11.4, 36.9),
          "style": "tag", "size": 28, "t": 0.4},
         {"kind": "prop", "prop": "caravel", "at": (-10.6, 37.6), "size": 200,
          "rot": 4, "t": 0.5},
     ]},
    # 4 - "And then they sighted Monte Pascoal, in Brazil."
    {"cam": (-38.6, -16.8, 52.0),
     "elements": [
         {"kind": "card", "text": "Land: Monte Pascoal.", "tag": "FIG. 04",
          "xy": (735, 26), "t": 0.05},
         {"kind": "prop", "prop": "flag", "at": (-39.03, -16.43), "size": 260,
          "rot": -3, "t": 0.2},
         {"kind": "label", "text": "BRAZIL", "at": (-43.0, -21.0),
          "style": "ransom", "size": 72, "t": 0.7},
     ]},
]
