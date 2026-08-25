from google.colab import drive
drive.mount('/content/drive')
!pip install Flask werkzeug tensorflow numpy opencv-python Pillow pyngrok pdfkit flask-cors

!apt-get install -y wkhtmltopdf
!pip install beautifulsoup4
%cd "/content/drive/My Drive/Smart_Lung_Cancer_Project/"
!pytest
