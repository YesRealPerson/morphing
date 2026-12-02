"""Class names and palettes for Sapiens body-part segmentation models.

Extracted from facebookresearch/sapiens lite/demo/classes_and_palettes.py.
The Goliath models predict 28 classes: the original 34 Goliath classes minus
Eyeglass_Frame, Eyeglass_Lenses, Visible_Badge, Chair, Lower_Spandex and Headset.
Palette colors are RGB.
"""

GOLIATH_SEG_CLASSES = ['Background', 'Apparel', 'Face_Neck', 'Hair', 'Left_Foot', 'Left_Hand', 'Left_Lower_Arm',
 'Left_Lower_Leg', 'Left_Shoe', 'Left_Sock', 'Left_Upper_Arm', 'Left_Upper_Leg', 'Lower_Clothing',
 'Right_Foot', 'Right_Hand', 'Right_Lower_Arm', 'Right_Lower_Leg', 'Right_Shoe', 'Right_Sock',
 'Right_Upper_Arm', 'Right_Upper_Leg', 'Torso', 'Upper_Clothing', 'Lower_Lip', 'Upper_Lip',
 'Lower_Teeth', 'Upper_Teeth', 'Tongue']

GOLIATH_SEG_PALETTE = [[50, 50, 50], [255, 218, 0], [128, 200, 255], [255, 0, 109], [189, 0, 204], [255, 0, 218],
 [0, 160, 204], [0, 255, 145], [204, 0, 131], [182, 0, 255], [255, 109, 0], [0, 255, 255],
 [72, 0, 255], [204, 131, 0], [255, 0, 0], [72, 255, 0], [189, 204, 0], [182, 255, 0],
 [102, 0, 204], [32, 72, 204], [0, 145, 255], [14, 204, 0], [0, 128, 72], [235, 205, 119],
 [115, 227, 112], [157, 113, 143], [132, 93, 50], [82, 21, 114]]

# Foreground model: a single sigmoid channel (person vs. background).
FOREGROUND_CLASSES = ['Background', 'Foreground']
FOREGROUND_PALETTE = [[0, 0, 0], [255, 255, 255]]

# Groups of Goliath classes that are handy for morphing masks.
GOLIATH_SEG_GROUPS = {
    'head': ['Face_Neck', 'Hair', 'Lower_Lip', 'Upper_Lip', 'Lower_Teeth', 'Upper_Teeth', 'Tongue'],
    'face': ['Face_Neck', 'Lower_Lip', 'Upper_Lip', 'Lower_Teeth', 'Upper_Teeth', 'Tongue'],
    'mouth': ['Lower_Lip', 'Upper_Lip', 'Lower_Teeth', 'Upper_Teeth', 'Tongue'],
    'person': GOLIATH_SEG_CLASSES[1:],
}

# number of output channels -> (class names, palette)
CLASS_SETS = {
    28: (GOLIATH_SEG_CLASSES, GOLIATH_SEG_PALETTE),
    1: (FOREGROUND_CLASSES, FOREGROUND_PALETTE),
}
