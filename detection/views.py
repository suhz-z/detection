from django.shortcuts import render
from .models import VideoProcess
from .processor import process_video

def upload_video(request):
    processed_url = None
    if request.method == 'POST':
        obj = VideoProcess(video_file=request.FILES['video_file'])
        obj.save()
        output_path = process_video(obj.video_file.path)
        obj.processed_file.name = output_path.replace('media/', '')
        obj.completed = True
        obj.save()
        processed_url = obj.processed_file.url
    return render(request, 'upload.html', {'processed': processed_url})
