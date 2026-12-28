from PIL import Image
W=Image.new('RGB',(2000,1900))
B={'0511_174407626':(850,500,2700,1900),'0511_174424572':(100,800,2500,2300),'0515_155315127':(100,900,3024,2900),'0515_155317332':(1300,1100,3024,2900)}
for i,(k,b) in enumerate(B.items()):
    im=Image.open(k+'.jpg').crop(b); im.thumbnail((1000,940)); print(k,b,im.size); W.paste(im,((i%2)*1000,(i//2)*950))
W.save('_ov2.png')
