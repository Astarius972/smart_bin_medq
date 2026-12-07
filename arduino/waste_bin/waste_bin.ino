// Smart bin receiver for waste_bin.py
// Reads one letter per line over USB serial (9600 baud):
//   P = paper, L = plastic, M = metal, O = organic, X = other
// Turns a servo to that group's chute, waits, then returns home.
// Replies "OK <letter>" (or "ERR <text>") so the Mac can see it worked.
//
// Wiring (example): servo signal -> pin 9, servo power -> 5V (use an external
// 5V supply for bigger servos, with GND shared with the Arduino), LED on pin 13.

#include <Servo.h>

const int SERVO_PIN = 9;
const int LED_PIN = 13;
const int HOME_ANGLE = 90;
const unsigned long HOLD_MS = 1500;   // how long to stay at the chute

Servo chute;

int angleFor(char c) {
  switch (c) {
    case 'P': return 20;    // paper
    case 'L': return 60;    // plastic
    case 'M': return 120;   // metal
    case 'O': return 160;   // organic
    case 'X': return HOME_ANGLE;  // other: no chute, just blink
    default:  return -1;
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(LED_PIN, OUTPUT);
  chute.attach(SERVO_PIN);
  chute.write(HOME_ANGLE);
  Serial.println("READY");
}

void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  char c = line.charAt(0);
  int angle = angleFor(c);
  if (angle < 0) {
    Serial.print("ERR unknown ");
    Serial.println(line);
    return;
  }

  digitalWrite(LED_PIN, HIGH);
  chute.write(angle);
  delay(HOLD_MS);
  chute.write(HOME_ANGLE);
  digitalWrite(LED_PIN, LOW);

  Serial.print("OK ");
  Serial.println(c);
}
