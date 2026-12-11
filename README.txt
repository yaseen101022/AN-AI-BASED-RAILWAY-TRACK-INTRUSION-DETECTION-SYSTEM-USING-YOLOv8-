RAILWAY TRACK INTRUSION DETECTION - USER-DEFINED DANGER ZONES

WHAT CHANGED
- Removed the hardcoded/default danger-zone polygon.
- Users can draw a polygon with 3 or more clicks directly on each video panel.
- Each stream (Optical and Thermal) has an independent danger zone.
- Finish Zone saves the polygon; Undo Point removes the last unfinished vertex.
- Reset Zone clears the selected stream's polygon.
- Detection alerts are disabled for a stream until its polygon is completed.
- Object entry is tested using the bottom-center of the detected bounding box.
- The detector checks people, common vehicles, and COCO animal classes.
- Click mapping accounts for the displayed thumbnail's size and centered position.
- The selected polygon remains active while the video is processed.

INSTALLATION (WINDOWS)
1. Extract this ZIP.
2. Open Command Prompt in the extracted folder.
3. Install dependencies:
      py -m pip install -r requirements.txt
4. Run:
      py main_gui.py

HOW TO USE
1. Load an Optical video and/or Thermal video (or select cameras).
2. Click Start Detection.
3. On the relevant video panel, click at least 3 points around the danger zone.
   Click the points in order around the boundary; the last point connects to the first.
4. Click Finish Zone for that stream.
5. Repeat separately for the other stream if required.
6. Use Undo Point while drawing, or Reset Zone to clear and redraw the zone.
7. Stop ends processing.

IMPORTANT
- Zones are defined in each stream's original frame coordinates. Draw them again
  whenever the camera viewpoint or framing changes.
- This remains a prototype. YOLOv8n is a general pretrained model and can miss
  objects, especially in distant, crowded, low-light, or thermal imagery.
- Thermal imagery may require a thermal-trained model and representative validation.
- The bottom-center of a bounding box is only an approximation of ground contact.
- Validate performance with representative footage. Do not use this prototype for
  railway signalling or as a certified operational safety system.
