import os
import cv2

def create_directories(categories, directory='Image/'):
    for category in categories:
        category_path = os.path.join(directory, category)
        if not os.path.exists(category_path):
            os.makedirs(category_path)
def capture_images(categories, directory='Image/'):
    cap = cv2.VideoCapture(0)
    count = {category: 0 for category in categories}

    while True:
        _, frame = cap.read()
        row = frame.shape[1]
        col = frame.shape[0]

        cv2.rectangle(frame, (0, 40), (300, 400), (255, 255, 255), 2)
        cv2.imshow("data"
                   , frame)
        cv2.imshow("ROI", frame[40:400, 0:300]) 
        frame_roi = frame[40:400, 0:300]
        interrupt = cv2.waitKey(10)

        key_mapping = {'h': 'Hello', 't': 'Thank you', 'y': 'Yes', 'n': 'No'}
        for key, category in key_mapping.items():
            if interrupt & 0xFF == ord(key):
                count[category] += 1
                cv2.imwrite(os.path.join(directory, category, f"{count[category]}.png"), frame_roi)
        
        if interrupt & 0xFF == ord('q'):
            break
    
    cap.release("a")
    cv2.destroyAllWindows()

if __name__ == "__main__":
    categories = ['Hello', 'Thank you', 'Yes', 'No']
    create_directories(categories)
    capture_images(categories)
