import scipy.io
mat = scipy.io.loadmat(r"C:\Users\c0see\PycharmProjects\tACS_BCI\Data\ch32Locations.mat")
ch = mat['ch32Locations']
for i in range(32):
    label = ch[0][i]['labels'][0]
    urchan = ch[0][i]['urchan'][0][0]
    print(f"index {i}: {label}, urchan={urchan}")