import cv2
import numpy as np
import time
import poseModule as pm

camWidth = 1280
camHeight = 720

cap = cv2.VideoCapture(0)
pTime = 0

cap.set(3, camWidth)
cap.set(4, camHeight)   

detector = pm.poseDetector()

count = 0 
dir = 0 #direction of curl, 0 for up and 1 for down

while True:
    ret, img = cap.read()

    img = detector.findPose(img, draw=False)
    ldmList = detector.getPosition(img, draw=False)
    # print(ldmList)

    if len(ldmList) != 0:
        #left arm
        # img = detector.findAngle(img, 11, 13, 15, draw=True) 

        #right arm
        angle = detector.findAngle(img, 12, 14, 16, draw=True) 

        per = np.interp(angle, (55, 170), (100, 0)) #i.e. 0 at starting at 170 and 100 at 50 when one curl done
        bar = np.interp(angle, (55, 170), (100, 550))
        # print(f'Angle: {angle}, Percentage: {per}')

        color = (0, 0, 255)
        if per == 100:
            color = (0, 255, 0)
            if dir == 0:
                count += 0.5
                dir = 1
        if per == 0:
            color = (0, 255, 0)
            if dir == 1:
                count += 0.5
                dir = 0

        # Bar
        cv2.rectangle(img, (1180, 100), (1215, 550), color, 3)
        cv2.rectangle(img, (1180, int(bar)), (1215, 550), color, cv2.FILLED)
        cv2.putText(img, f'{int(per)}%', (1150, 80), cv2.FONT_HERSHEY_PLAIN, 3, (155, 0, 0), 3)

        # print(count)
        if count < 10:
            cv2.rectangle(img, (0, 520), (200, 720), (0, 255, 0), cv2.FILLED)
            img = cv2.putText(img, f'{str(int(count))}', (70, 650), cv2.FONT_HERSHEY_DUPLEX, 3, (155, 0, 0), 20)
        else:
            cv2.rectangle(img, (0, 520), (270, 720), (0, 255, 0), cv2.FILLED)
            img = cv2.putText(img, f'{str(int(count))}', (70, 650), cv2.FONT_HERSHEY_DUPLEX, 3, (0, 0, 155), 20)






    cTime = time.time()
    fps = 1/(cTime - pTime)
    pTime = cTime

    cv2.putText(img, f'FPS: {int(fps)}', (20, 60), cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 0), 3)

    cv2.imshow('frame', img)
    if cv2.waitKey(1) == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()

    