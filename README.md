# Smart Bin — camera-based waste sorting with Arduino

A webcam looks at a piece of trash, the computer works out whether it is **paper, plastic,
metal or organic**, and an Arduino gets a signal to sort it into the right compartment.

Everything runs locally on a Mac with Apple Silicon. The Apple GPU (MPS) is used automatically; other machines fall back to the CPU.

```
camera frame ──► object detector ──► crop of the clearest object ──► waste classifier
                 (finds & boxes it)                                    (10 classes → 5 groups)
                                                                              │
             Arduino ◄── one serial signal per item ◄── smoothing + confirmation
```

## Features

- **Photo classifier:** sort a single image or a whole folder, with results saved to CSV (`waste.py`)
- **Live camera view:** real-time classification with a colored on-screen overlay (`waste_cam.py`)
- **Smart-bin mode:** used by the bin itself (`waste_bin.py`)
  - finds the objects in the frame, draws a box around the clearest one, and ignores people, faces and hands
  - smooths the answer over several frames so the label doesn't flicker
  - sends **one** signal per item to an Arduino over USB serial, and locks until the item is removed
  - `--target plastic` reacts to one chosen group only
  - collects your own labeled samples with keys 1–5, and measures accuracy with `--eval`
- **Arduino sketch:** turns a servo to the matching chute (`arduino/waste_bin/waste_bin.ino`)

## Groups

| Model class                                   | Group   | Serial signal |
|-----------------------------------------------|---------|---------------|
| Paper, Cardboard                              | paper   | `P`           |
| Plastic                                       | plastic | `L`           |
| Metal                                         | metal   | `M`           |
| Biological                                    | organic | `O`           |
| Battery, Clothes, Glass, Shoes, Trash         | other   | `X`           |

## Setup

Requirements: Python 3.10+ and macOS. Linux and Windows work too, but the `.command` launcher is for macOS.

```bash
git clone <this repo>
cd <repo folder>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the two pretrained models (a few hundred MB) into `~/.cache/huggingface`.

On macOS you can also just double-click `run_bin.command`. The first run creates the venv and installs everything from `requirements.txt`; after that it starts the smart bin straight away. Its output is saved to `bin_log.txt`.

## Usage

### Classify photos

```bash
python fetch_test_images.py         # optional: a few sample photos in test_images/
python waste.py test_images/        # a folder (.jpg .jpeg .png .webp .bmp)
python waste.py photo.jpg           # one image
```

```
metal_aluminum_can.jpg: METAL (100.0%)
    Metal       -> metal    0.9995
    Plastic     -> plastic  0.0002
    Trash       -> other    0.0001
```

### Live camera

```bash
python waste_cam.py        # built-in camera
python waste_cam.py 1      # USB webcam
```

Hold the item inside the square. Press `s` to save a snapshot, and `q` to quit.
On first use, allow camera access for Terminal (System Settings → Privacy & Security → Camera).

### Smart bin

```bash
python waste_bin.py                          # camera 0, Arduino auto-detected
python waste_bin.py --camera 1 --no-mirror   # USB webcam mounted over the bin
python waste_bin.py --target plastic         # only signal for plastic
python waste_bin.py --port /dev/cu.usbmodem1101
python waste_bin.py --no-serial              # dry run, signals are only printed
python waste_bin.py --test test_images       # no camera; boxed results in test_out/
```

Keys in the video window:

| Key | Action |
|-----|--------|
| `1`–`5` | save the frame as a labeled sample (1 paper, 2 plastic, 3 metal, 4 organic, 5 other) |
| `s` | snapshot |
| `r` | reset, so the same item can signal again |
| `q` / `Esc` | quit |

An item counts as **confirmed** when the smoothed answer holds for 4 of the last 5 analyses with at least 60% confidence.
The signal is then sent once, and the next one goes out only after the item leaves the view.

### Measure accuracy on your own items

1. Run `waste_bin.py`, show each item, and press its number key. Aim for about 15–20 frames per group, from different angles.
2. Run `python waste_bin.py --eval`. It prints the overall accuracy, a confusion matrix and every mistake.

## Код хэрхэн ажилладаг вэ

Гурван Python скрипт нэг ангилагчийг хуваалцаж, түүн дээрээ давхарлаж бүтээгдсэн.

**`waste.py` — ангилагч (хуваалцдаг цөм).**
`load_classifier()` нь SigLIP2 моделийг нэг удаа ачаална. Зураг өгөхөд моделийн 10 ангийн оноог
буцаадаг ба `to_group()` нь `LABEL_TO_GROUP`-ийн тусламжтайгаар ангиллыг таван группын аль нэг рүү
буулгана (жишээ нь *Cardboard* → `paper`, *Biological* → `organic`, ангилагдаагүй бусад бүгд → `other`).
`waste_cam.py` нь үүнийг өнгөт давхаргатай шууд камерын цонхонд ашигладаг.

**`waste_bin.py` — smart-bin урсгал (pipeline).** Кадр бүр таван үе шат дамжина:

1. **Илрүүлэх (Detect).** OWL-ViT илрүүлэгч `OBJECT_QUERIES` доторх хэллэгүүдээр кадраас объект хайж,
   хамгийн тод хайрцгийг сонгож, хүн/нүүр/гарыг үл тооно. Тэр хайрцгийг таслан авна.
2. **Ангилах (Classify).** Тасласан хэсгийг ангилагчаар оруулна. 10 ангийн оноог таван группын оноо
   болгон нэгтгэнэ (`analyze` доторх `groups`, [waste_bin.py:196](waste_bin.py#L196)).
3. **Тэгшлэх (Smooth)** (`Smoother`, [waste_bin.py:203](waste_bin.py#L203)). Группын оноо болон хайрцгийг
   өмнөх кадартай холино (exponential moving average, `SMOOTH_ALPHA`). Өөр групп `SWITCH_MARGIN`-ээр
   тодорхой түрүүлж байж л сонгосон групп солигддог тул шошго анивчдаггүй.
4. **Шийдэх (Decide)** (`Decider`, [waste_bin.py:241](waste_bin.py#L241)). Кадр тус бүрийн урсгалыг нэг эд
   зүйлд **нэг** дохио болгон хувиргана. Сүүлийн `WINDOW` шинжилгээний `NEED`-д нь дунджаар `MIN_CONF`-оос
   дээш итгэлцлээр түрүүлсэн үед групп *батлагдана*. Дохио явуулсны дараа тухайн группыг түгжиж (`signaled`),
   эд зүйл харагдахаа болих хүртэл (`EMPTY_RESET` хоосон кадр) хадгална; `COOLDOWN` нь хоёр дохионы хоорондох
   доод хугацааг тогтооно.
5. **Дохиолох (Signal).** Батлагдсан группыг `SIGNALS`-аар үсэг болгон хувиргаж Arduino руу бичнэ.

`--eval` нь ижил ангилагчийг хадгалсан дээжүүд (`dataset/<group>/`) дээр дахин ашиглаж, нарийвчлал ба
confusion matrix хэвлэнэ; `--test` нь бүх урсгалыг зурган хавтас дээр ажиллуулж, хайрцагласан үр дүнг
`test_out/`-д хадгална.

## Arduino

Serial: 9600 baud, one line per signal (`P\n`, `L\n`, `M\n`, `O\n`, `X\n`).

The example sketch moves a servo on **pin 9** to a chute angle for each group, waits 1.5 s and returns home.
It also lights the LED on pin 13 and replies `OK <letter>`, which `waste_bin.py` prints.

1. Open `arduino/waste_bin/waste_bin.ino` in the Arduino IDE, adjust the angles and pins, then upload.
2. Connect the board over USB and run `waste_bin.py`. The port is found automatically.
3. Close the IDE's Serial Monitor first, because only one program can use the port at a time.

Use an external 5 V supply for larger servos, with its GND shared with the Arduino.

### Код Arduino-той хэрхэн холбогддог вэ

**Mac тал (`waste_bin.py`):**

- **Үсгийн буулгалт.** `SIGNALS = {"paper":"P", "plastic":"L", "metal":"M", "organic":"O", "other":"X"}`
  ([waste_bin.py:73](waste_bin.py#L73)). Групп бүрт нэг үсэг ногдоно.
- **Портыг олох.** `find_arduino_port()` ([waste_bin.py:280](waste_bin.py#L280)) нь системийн serial
  портуудыг гүйж үзээд `usbmodem`, `usbserial`, `wchusbserial`, `ttyACM`, `ttyUSB` нэртэй эхнийхийг
  Arduino гэж үзнэ. Гараар `--port /dev/cu.usbmodem1101` гэж зааж болно; олдохгүй бол `--no-serial`-аар
  зөвхөн дэлгэцэнд хэвлэнэ.
- **Холбогдох.** `Arduino` класс ([waste_bin.py:293](waste_bin.py#L293)) нь pyserial-аар портыг 9600
  baud-аар нээнэ. Нээсний дараа **2 секунд хүлээнэ**, учир нь ихэнх плата порт нээгдэхэд автоматаар reset
  болдог; дараа нь оролтын буферыг цэвэрлэнэ.
- **Илгээх.** `send()` нь `"<үсэг>\n"` гэж бичээд flush хийнэ ([waste_bin.py:301](waste_bin.py#L301)).
  Нэг эд зүйлд яг нэг удаа илгээнэ.
- **Хариу унших.** `replies()` ([waste_bin.py:305](waste_bin.py#L305)) нь платаас ирсэн мөрүүдийг
  (`READY`, `OK <үсэг>`, `ERR ...`) уншиж, үндсэн давталт дотор дэлгэцэнд хэвлэнэ.

**Arduino тал (`waste_bin.ino`):**

- `setup()` нь 9600 baud нээж, серво моторыг `HOME_ANGLE`-д тавьж, `READY` хэвлэнэ.
- `loop()` нь нэг мөр уншиж, эхний үсгийг нь аваад `angleFor()`-оор харгалзах өнцгийг тодорхойлно, серво
  мотор тэр өнцөг рүү эргэж (`chute.write(angle)`), `HOLD_MS` хүлээгээд `HOME_ANGLE` рүү буцаж, эцэст нь
  `OK <үсэг>` гэж хариу бичнэ.

**Нэг порт — нэг программ.** Serial портыг нэг зэрэг зөвхөн нэг программ ашиглаж чадна. Тиймээс
`waste_bin.py` ажиллуулахаасаа өмнө Arduino IDE-ийн Serial Monitor-г заавал хаа.

## Configuration

All tuning values are at the top of `waste_bin.py`:

| Setting | Default | Meaning |
|---|---|---|
| `NEED` / `WINDOW` | 4 / 5 | how many of the last analyses must agree |
| `MIN_CONF` | 0.60 | confidence needed to send a signal |
| `SMOOTH_ALPHA` | 0.25 | how quickly the averaged answer reacts (lower = steadier) |
| `SWITCH_MARGIN` | 0.15 | lead another group needs before the answer changes |
| `COOLDOWN` | 3.0 s | minimum time between two signals |
| `OBJECT_QUERIES` | — | phrases the detector searches for |

## Results so far

| Test | Result |
|------|--------|
| `waste.py` on the sample photos (`test_images/`) | 8/8 correct; confidence 33–100% (lowest: a full bag of mixed trash) |
| `waste_bin.py --test` on the same photos | 7/8 correct, ~90–150 ms per frame on an M-series Mac; the miss is a photo of a whole pile of food, where the detector boxed the wrong part |
| Live webcam, hand-held items | works, but confidence is often only ~50% |

The classifier was trained on clean photos, while a webcam image is darker, blurrier and has a hand and background in it.
The next step is to collect labeled webcam samples (keys 1–5), measure them with `--eval`, and train a small calibration layer on them.

## Project structure

```
waste.py                  photo / folder classifier (shared model loading)
waste_cam.py              live camera classifier
waste_bin.py              smart-bin mode: detection, smoothing, Arduino signals, eval
fetch_test_images.py      downloads sample photos from Wikipedia into test_images/
arduino/waste_bin/        Arduino receiver sketch
run_bin.command           one-click macOS launcher (sets up the venv, then runs the smart bin)
requirements.txt
```

## Models used

- Waste classifier: [`prithivMLmods/Augmented-Waste-Classifier-SigLIP2`](https://huggingface.co/prithivMLmods/Augmented-Waste-Classifier-SigLIP2) (Apache-2.0)
- Object detector: [`google/owlvit-base-patch32`](https://huggingface.co/google/owlvit-base-patch32) (Apache-2.0)

Both are pretrained models used as they are, downloaded from Hugging Face at runtime.
