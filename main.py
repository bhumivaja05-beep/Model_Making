import cv2
from ultralytics import YOLO

def main():
    # 1. Load the customized YOLOv8 model for medicinal plants
    # Adjust this path if your model weights are located elsewhere
    custom_model_path = r"runs\detect\train9\weights\best.pt"
    try:
        model = YOLO(custom_model_path)
        print(f"Loaded custom model from: {custom_model_path}")
    except Exception as e:
        print(f"Error loading custom model: {e}")
        print("Please ensure you have trained the model and 'best.pt' file exists.")
        return

    # 2. Load the standard pretrained YOLOv8 model as a fallback
    # This detects objects from the COCO dataset, where class 58 is 'potted plant'
    # We use this to identify if there is an "Other plant/leaf" that our custom model didn't catch.
    try:
        fallback_model = YOLO("yolov8n.pt")
    except Exception as e:
        print(f"Error loading fallback model: {e}")
        fallback_model = None

    # Initialize the camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not access the camera. Check your webcam connection.")
        return

    print("\n========================================================")
    print(" CAMERA ACTIVE: ")
    print(" - Press 'c' to Capture an image and analyze it.")
    print(" - Press 'q' to Quit the program.")
    print("========================================================\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab a frame from the camera.")
            break

        # Show the live feed
        cv2.imshow("Medicinal Plant Detector (Live) - Press 'c' to Capture, 'q' to Quit", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Exiting application...")
            break
        elif key == ord('c'):
            print("\nImage captured! Analyzing...")
            
            # Run inference on the captured frame using custom model
            results = model(frame)
            
            detected_target = False
            best_name = ""
            best_conf = 0.0
            
            # Process results for our specific medicinal plants
            if len(results) > 0:
                for r in results:
                    for box in r.boxes:
                        conf = float(box.conf[0])
                        cls_index = int(box.cls[0])
                        class_name = model.names[cls_index]
                        
                        # Only consider detections with reasonable confidence
                        if conf > 0.4:
                            detected_target = True
                            if conf > best_conf:
                                best_conf = conf
                                best_name = class_name
            
            if detected_target:
                # Expected Output Logic checking
                if best_name == "AloeVera" or best_name == "Aloe Vera":
                    print("-> Aloe Vera detected")
                elif best_name == "Neem":
                    print("-> Neem detected")
                elif best_name == "Tulsi":
                    print("-> Tulsi detected")
                else:
                    # In case of any other named classes from the custom model
                    print(f"-> {best_name} detected")
                
                # Output image with plotted bounding box, name, and confidence
                output_image = results[0].plot()
                cv2.imshow("Detection Result", output_image)
                
            else:
                # If custom model detects nothing, check with fallback model
                other_plant_found = False
                fallback_results = None
                
                if fallback_model is not None:
                    fallback_results = fallback_model(frame)
                    for r in fallback_results:
                        for box in r.boxes:
                            cls_index = int(box.cls[0])
                            # COCO class 58 is 'potted plant'
                            if cls_index == 58 and float(box.conf[0]) > 0.3:
                                other_plant_found = True
                                break
                
                if other_plant_found:
                    print("-> Other plant/leaf found")
                    # Plot the result using the fallback model
                    output_image = fallback_results[0].plot()
                    cv2.imshow("Detection Result", output_image)
                else:
                    print("-> No plant/leaf detected")
                    # Just show the original frame
                    cv2.imshow("Detection Result", frame)

            print("NOTE: Press ANY KEY on the 'Detection Result' window to resume the camera.")
            
            # Wait for any key while the 'Detection Result' window has focus
            cv2.waitKey(0)
            cv2.destroyWindow("Detection Result")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
