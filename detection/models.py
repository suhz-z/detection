from django.db import models

# Create your models here.
from django.db import models

class VideoProcess(models.Model):
    video_file = models.FileField(upload_to='uploads/')
    processed_file = models.FileField(upload_to='processed/', null=True, blank=True)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    completed = models.BooleanField(default=False)
