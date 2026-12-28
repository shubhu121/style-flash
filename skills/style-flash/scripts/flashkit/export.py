import json
import subprocess

def write_mp4(frames, path, fps='20/3', loops=4, crf=16):
    h, w = frames[0].shape[:2]
    data = b''.join(f.tobytes() for f in frames * loops)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h), '-r', fps, '-i', '-',
           '-c:v', 'libx264', '-preset', 'slow', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-movflags', '+faststart', path]
    subprocess.run(cmd, input=data, check=True)

def write_gif(frames, path, size=(720, 480), fps='20/3', colors=256, dither='sierra2_4a'):
    h, w = frames[0].shape[:2]
    data = b''.join(f.tobytes() for f in frames)
    fc = 'scale=%d:%d:flags=lanczos,split[a][b];[a]palettegen=stats_mode=single:max_colors=%d[p];[b][p]paletteuse=dither=%s:diff_mode=rectangle' % (size[0], size[1], colors, dither)
    cmd = ['ffmpeg', '-y', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '%dx%d' % (w, h), '-r', fps, '-i', '-', '-filter_complex', fc, '-loop', '0', path]
    subprocess.run(cmd, input=data, check=True)

def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height,nb_read_frames,avg_frame_rate,codec_name:format=duration,size', '-of', 'json', path],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)
