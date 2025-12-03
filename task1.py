import cv2
import numpy as np
import os
import glob


SCENE_PATH = 'dataset/test_scene.jpg'   
TEMPLATES_DIR = 'dataset'                
OUTPUT_FILENAME = 'static/task1_result.jpg'
MATCH_THRESHOLD = 0.6                   
MIN_SCALE = 0.05                         
MAX_SCALE = 0.5                          
NMS_OVERLAP_THRESHOLD = 0.3              


IGNORE_FILES = [
    'test_scene.jpg',      
    'task2_source.jpg',    
    'task1_result.jpg',    
    'result.jpg',
    '.DS_Store'          
]

def run_detection():
    print("--- Task 1 Started ---")

    if not os.path.exists(SCENE_PATH):
        print(f"Error: {SCENE_PATH} not found.")
        return
    
    main_img = cv2.imread(SCENE_PATH)
    if main_img is None:
        print("Error: Could not read test_scene.jpg")
        return

    gray_main = cv2.cvtColor(main_img, cv2.COLOR_BGR2GRAY)
    
  
    all_detections = [] 

  
    all_files = glob.glob(os.path.join(TEMPLATES_DIR, "*"))
    valid_templates = []

    for f_path in all_files:
        f_name = os.path.basename(f_path)
        if f_name.lower().endswith(('.jpg', '.png', '.jpeg')) and f_name not in IGNORE_FILES:
            valid_templates.append(f_path)

    print(f"Scanning with {len(valid_templates)} templates.")

   
    for t_path in valid_templates:
        t_name = os.path.basename(t_path).split('.')[0]
        
        template = cv2.imread(t_path)
        if template is None: continue

        gray_template = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        (tH_orig, tW_orig) = gray_template.shape[:2] 

        
        if tH_orig > gray_main.shape[0] or tW_orig > gray_main.shape[1]:
            continue

        
        scales = np.linspace(MIN_SCALE, MAX_SCALE, 100)[::-1] 

        for scale in scales:
            resized_w = int(tW_orig * scale)
            resized_h = int(tH_orig * scale)
            
           
            if resized_w > gray_main.shape[1] or resized_h > gray_main.shape[0] or resized_w < 20 or resized_h < 20:
                continue

           
            resized_t = cv2.resize(gray_template, (resized_w, resized_h))
            res = cv2.matchTemplate(gray_main, resized_t, cv2.TM_CCOEFF_NORMED)
            (_, max_val, _, max_loc) = cv2.minMaxLoc(res)

           
            if max_val >= MATCH_THRESHOLD:
               
                all_detections.append([
                    max_loc[0], 
                    max_loc[1], 
                    resized_w, 
                    resized_h, 
                    max_val, 
                    t_name,
                    tW_orig, 
                    tH_orig  
                ])

   

    if not all_detections:
        print("No objects found above the matching threshold.")
        cv2.imwrite(OUTPUT_FILENAME, main_img)
        return

    
    boxes = np.array([[d[0], d[1], d[0] + d[2], d[1] + d[3]] for d in all_detections])
    scores = np.array([d[4] for d in all_detections])

    
    indices = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), MATCH_THRESHOLD, NMS_OVERLAP_THRESHOLD)

    result_img = main_img.copy()

  
    if len(indices) > 0:
        for i in indices.flatten():
            
            (x, y, w, h, score, t_name, tW_orig, tH_orig) = all_detections[i]
            
            x, y, w, h = int(x), int(y), int(w), int(h)
            
            
            print(f"[FINAL MATCH] {t_name}: {score*100:.1f}% at Scale {(w/tW_orig)*100:.1f}%")
            
            
            cv2.rectangle(result_img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            
       
            cv2.putText(result_img, t_name, (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    
    cv2.imwrite(OUTPUT_FILENAME, result_img)
    print(f"Saved final result to {OUTPUT_FILENAME}")

    
    h, w = result_img.shape[:2]
    
    display_width = 800
    display_height = int(h * (display_width / w))
    small = cv2.resize(result_img, (display_width, display_height))
    
    cv2.imshow("Task 1 Result (NMS Applied)", small)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_detection()