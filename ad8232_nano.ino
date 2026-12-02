const int pinECG = A5;

void setup() {
  Serial.begin(9600);
}

void loop() {
  int nilaiADC = analogRead(pinECG);
  
  Serial.println(nilaiADC);

  delay(35);
}