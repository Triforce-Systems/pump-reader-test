# Pump reader test

Try the on-phone pump reader before it goes into the Sendepad Petrol app.

**Open:** https://triforce-systems.github.io/pump-reader-test/

1. Choose the model (Round 5, the newest and default, or Round 4) and the
   fuel price (or type the station's price). Each model downloads once.
2. Tap **📷 Take photo** (a phone opens its camera; a computer shows the
   webcam), or **Upload pump photos** to pick one or more. Use real pumps:
   photos of a computer screen don't read.
3. Each photo shows the digits it found (green = amount, blue = litres,
   orange = price) and either **✅ Trusted** with the reading, or
   **❌ Not trusted** with the reason. Not trusted means the app would ask
   the AI, as it does today.

Everything runs in your browser: photos are not uploaded anywhere.

## What it does

- A digit detector (YOLO11n, round 5 or 4, trained on ~15,000 production
  pump photos) finds each 7-segment digit; it runs here with ONNX Runtime Web.
- `reader.js` groups the digits into rows and accepts a reading only when
  **amount = litres × price** on a real price (the station's price when you
  choose one), litres are at least 8 L, and the photo doesn't show two
  screens that both add up (also when the second screen is read a little
  off). A photo that doesn't read gets a second look zoomed in on its
  digits, then, for close-ups, a try shrunk.
- On 3,209 photos from stations the models never saw, with the station's
  price and the zoom: round 5 reads 90.7% of photos itself, 99.3% of those
  correctly (round 4: 89.0%, 99.3%).

`reader.js` is a line-for-line port of the Python rules used to train and
test the model, checked to give identical results on 3,512 photos.
