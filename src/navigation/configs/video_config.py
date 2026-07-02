"""Video generation configuration for navigation policies."""
from ml_collections import config_dict

# Video generation configuration
VIDEO_CONFIG = config_dict.create(
    # Output settings
    video_path="data/navigation/evaluation/videos",

    # Video parameters
    num_videos=3,
    camera="track",  # 'track', 'side', 'front'
    width=640,
    height=480,
    fps=30,
    render_every=2,  # Render every N steps (for performance)

    # Environment settings for video
    max_steps=500,  # Maximum steps per video episode

    # Rendering options
    show_goal=True,  # Show goal position in video
    show_trajectory=True,  # Show robot trajectory
    show_info_overlay=True,  # Show velocity/position info
    show_walls=True,  # Show wall boundaries
)

# Different video types configurations
VIDEO_TYPES = config_dict.create(
    basic=config_dict.create(
        show_goal=True,
        show_trajectory=False,
        show_info_overlay=False,
        show_walls=False,
    ),
    info=config_dict.create(
        show_goal=True,
        show_trajectory=True,
        show_info_overlay=True,
        show_walls=False,
    ),
    walls=config_dict.create(
        show_goal=True,
        show_trajectory=True,
        show_info_overlay=False,
        show_walls=True,
    ),
)