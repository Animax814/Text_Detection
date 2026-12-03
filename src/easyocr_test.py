import easyocr

reader = easyocr.Reader(['en'])

result = reader.readtext('dataset/images/102.jpg')

for item in result:
    print("Detected Text:", item[1])