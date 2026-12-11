"""
Downloads public railway intrusion demo videos from the repository listed below.
Run this script on a computer with internet access.
"""
import os
import urllib.request

os.makedirs("videos", exist_ok=True)

BASE = "https://raw.githubusercontent.com/shashikp93/railway-track-intrusion-detection/main/"
FILES = ["vid1.mp4", "vid2.mp4", "vid3.mp4", "vid4.mp4", "vid5.mp4"]

for filename in FILES:
    url = BASE + filename
    destination = os.path.join("videos", filename)
    if os.path.exists(destination) and os.path.getsize(destination) > 0:
        print(f"Already exists: {destination}")
        continue
    try:
        print(f"Downloading {filename} ...")
        urllib.request.urlretrieve(url, destination)
        print(f"Saved: {destination}")
    except Exception as exc:
        print(f"Could not download {filename}: {exc}")
        if os.path.exists(destination):
            os.remove(destination)

print("\nFinished. In the GUI, click Load Optical Video and choose a file in videos/.")
