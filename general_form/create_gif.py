from PIL import Image, ImageDraw, ImageFont

# Função para adicionar texto na imagem
def add_iteration_text(image, iteration):
    draw = ImageDraw.Draw(image)
    # Define a fonte (ajuste o caminho se necessário)
    try:
        font = ImageFont.truetype("arial.ttf", 30)  # Fonte e tamanho
    except:
        font = ImageFont.load_default()  # Usa uma fonte padrão se 'arial' não estiver disponível
    
    text = f"Iter {iteration}"
    
    # Calcula as dimensões do texto
    text_bbox = draw.textbbox((0, 0), text, font=font)
    text_width = text_bbox[2] - text_bbox[0]
    text_height = text_bbox[3] - text_bbox[1]

    # Posição do texto (canto inferior direito)
    position = (image.width - text_width - 10, image.height - text_height - 10)

    # Adiciona o texto na imagem
    draw.text(position, text, fill="white", font=font, stroke_width=2, stroke_fill="black")
    return image

# Lista de imagens com texto adicionado
images = []
for i in range(1, 11):
    img = Image.open(f"../plots/output_flux_iter_{i}.png")
    img_with_text = add_iteration_text(img, i)  # Adiciona a iteração
    images.append(img_with_text)

# Salva o GIF
images[0].save(
    "../plots/output_flux.gif",      # Nome do arquivo de saída
    save_all=True,         # Salva todas as imagens
    append_images=images[1:],  # Adiciona as outras imagens
    duration=500,          # Duração entre os frames (ms)
    loop=0                 # Loop infinito
)

print("GIF criado com texto nas imagens!")
