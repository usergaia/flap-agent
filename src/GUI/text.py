import pygame

TEXT = (25, 25, 25)
fonts = {}

def font(size):
    if size not in fonts:
        pygame.font.init()
        fonts[size] = pygame.font.Font(None, size)
    return fonts[size]

def write(screen, text, x, y, size=24, color=TEXT, align="left"):
    """Write one line with its middle at height y. Returns the area it covers."""
    image = font(size).render(text, True, color)
    rect = image.get_rect(centery=y)
    setattr(rect, {"left": "left", "center": "centerx", "right": "right"}[align], x)
    screen.blit(image, rect)
    return rect
