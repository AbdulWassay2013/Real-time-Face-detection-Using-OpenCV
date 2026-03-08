import cv2
#load the pre-trained haar cascade classifier for face detection

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades+"haarcascade_frontalface_default.xml")

#start video capture
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error could not open the camera")
    exit()
while True:
    #capture frame by frame
    ret,frame = cap.read()
    
    #if frame is red correctly,ret will be true
    if not ret:
        print("Error Failed To capture Image")
        break
    # convert frame to grayscale() face detection works better in grayscale
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)

    # detect faces in the grayscale
    faces = face_cascade.detectMultiScale(gray,scaleFactor = 1.1,minNeighbors = 5,minSize = (30,30))

    #draw rectangle around the faces
    for (x,y,w,h) in faces:
        cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),-1)#blue rectangle with thickness 2
    #display the resultant frame
    cv2.imshow("face detection-press q to quit",frame)

    #break the loop when q key is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#release the capture and close any open windows
cap.release()
cv2.destroyAllWindows()