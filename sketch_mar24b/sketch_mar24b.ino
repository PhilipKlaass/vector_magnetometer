int analogPinX = A3;
int analogPinY = A1; 
int analogPinZ = A2; 

const int sensorPin = 2; // Pin connected to the OUT pin of the module
int sensorState = 0;
int sensorState_old = 0;     // Variable to store the sensor state
float count = 0;
float rev = 0;

int valX = 0;
int valY = 0;
int valZ = 0;

float time = 0;

int maxADC = 1023;
int quiesVoltage = 5000;
float adc_to_mv = 5000/1023;
float mv_to_G = 1/1.3;

void setup() {
  pinMode(sensorPin, INPUT);
  Serial.begin(9600);           //  setup serial
}

void loop() {

  sensorState_old = sensorState;
  sensorState = digitalRead(sensorPin);

  if (sensorState != sensorState_old && sensorState ==1) {
    count += 1;
  }

  time = time + millis();
  valX = analogRead(analogPinX);
  valY = analogRead(analogPinY);
  valZ = analogRead(analogPinZ);
  
  rev = count/20;

  Serial.print(time);
  Serial.print("   ");
  Serial.print(rev);
  Serial.print("   ");
  Serial.print(valX);
  Serial.print("   ");
  Serial.print((valX - 511)*adc_to_mv*mv_to_G);
  Serial.print("   ");
  Serial.print(valY);
  Serial.print("   ");
  Serial.print((valY-511)*adc_to_mv*mv_to_G);
  Serial.print("   ");
  Serial.print(valZ);
  Serial.print("   ");
  Serial.print((valZ-511)*adc_to_mv*mv_to_G);
  Serial.println();
  
  

  delay(80);
}