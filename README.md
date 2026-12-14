# Wonderlight videos

Finished Wonderlight Shorts. Each Short is two files in `videos/`:

- `<date>-<slug>.mp4`: the video
- `<date>-<slug>.json`: title, description, tags and the video path

A commit whose message is `Post Short: <date>-<slug>` tells the Zapier workflow to upload that Short to YouTube. Other commits are ignored.
