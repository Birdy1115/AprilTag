from pupil_apriltags import Detector
import cv2
import numpy as np
import time
AprilTag = {
   0 : "Far left side",
   1 : "Left Bottom",
   2 : "Right of 1",
   3 : "Left of 4",
   4 : "Right Bottom",
   5 : "Far Right side",
   6 : "Red Team zone battery",
   7 : "Red team outer wall",
   8 : "Red sides top",
   9 : "Blue sides top",
   10 : "Blue team outer wall",
   11 : "Blue team zone battery"
}

detector = Detector(
   families="tag36h11",     #The specific family of AprilTags to detect
   nthreads=1,              #Number of CPU threads to use         
   quad_decimate=.5,        #Image decimation factor: lower = more accurate, slower; 1.0 = full resolution  
   quad_sigma=0.0,          #Gaussian blur sigma; 0.0 = no blur
   refine_edges=True,       #Whether to refine tag corner edges for more precision
   decode_sharpening=.25,   #Sharpens thresholding for decoding; higher = more contrast-sensitive
   debug=False              #debug mode off (outputs more visuals if true)
)

#Function
#Runs apriltag detection on a grayscale image
def at_detector(grayscale_image_numpy_array):
   #run detection using detector object
   detections = detector.detect(grayscale_image_numpy_array)
   
   #print how many tags were found
   if(len(detections) > 0):
    print(f"Detected {len(detections)} tags.")
   #loop through all detected tags and print their details
   for det in detections:
        #each object has properties like tag_id, center and corners
        print(f"ID={det.tag_id}, Center={det.center}, Corners={det.corners}")
        #return to calling function
   return detections


#Function
#Opens webcam, caputre frames, and run detection until stopped with q
def capture_grayscale_for_detector():
    #open webcam
    cap = cv2.VideoCapture(1)

    #if not open print error
    if not cap.isOpened():
     print("Error: could not open camera")
     return

    #confirmation of opened camera
    print("Camera Opended successfully.")

    while True:
       #read one frame from camera
       ret, frame = cap.read()
        #if frame not read stop
       if not ret:
          print("Can't recieve fram.")
          break
       
       #convert the captured color image to grayscale
       grayscale_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

       #pass grayscale fram to detector
       detections = at_detector(grayscale_frame)

       #if at least one tag detected 
       if len(detections) > 0:
            #gets the unique id of the detected tag
            tag_id = detections[0].tag_id
            #prints tagID
            print(f"🎯 AprilTag detected! ID = {tag_id}\n")
            print(AprilTag[tag_id])
            time.sleep(1)
            
            
    #display the camera feed in a window  with title
       cv2.imshow('AprilTag Detection', frame)

        #if  user presses q quit
       if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Manually exited.")
            break
       
    #release camera
    cap.release()
    #close opencv windows
    cv2.destroyAllWindows()
    #delete detector
    del detector

    #entry of the script
if   __name__ == "__main__":
        capture_grayscale_for_detector()

