import cv2
from PIL import Image

image_path = 'cat.jpg'
image = cv2.imread(image_path)

cascade_path = cv2.data.haarcascades + "haarcascade_frontalcatface_extended.xml"
cat_face_cascade = cv2.CascadeClassifier(cascade_path)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cat_face = cat_face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
print(cat_face)

cat = Image.open(image_path).convert("RGBA")
glasses = Image.open("glasses.png").convert("RGBA")
boroda = Image.open("boroda.png").convert("RGBA")
shlapa = Image.open("shlapa.png").convert("RGBA")

for (x, y, w, h) in cat_face:
    resized_glasses = glasses.resize((w, int(h / 2.7)))
    cat.paste(resized_glasses, (x, int(y + h / 4)), resized_glasses)

    resized_boroda = boroda.resize((w, int(h / 1.5)))
    cat.paste(resized_boroda, (x, int(y + h / 2)), resized_boroda)

    resized_shlapa = shlapa.resize((w, int(h / 1)))
    cat.paste(resized_shlapa, (x, int(y - h / 2)), resized_shlapa)

cat.save("cat_with_glasses_and_boroda.png")

cat_with_accessories = cv2.imread("cat_with_glasses_and_boroda.png")
cv2.imshow("Cat with glasses and bORODA", cat_with_accessories)

cv2.waitKey(0)
cv2.destroyAllWindows()