from django.urls import path
from . import views

urlpatterns = [
    # New simplified scholarship PDF upload
    path('upload/', views.upload_scholarship, name='upload_scholarship'),
    path('results/<int:pk>/', views.scholarship_results, name='scholarship_results'),
    path('submissions/', views.my_submissions, name='my_submissions'),
    path('submission/<int:pk>/', views.submission_detail, name='submission_detail'),
]