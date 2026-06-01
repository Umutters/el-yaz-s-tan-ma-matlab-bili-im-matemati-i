%% El Yazısı Rakam Tanıma - Yapay Sinir Ağı Eğitimi
clear; clc; close all;

fprintf('--- Yapay Sinir Ağı Projesi Başlatıldı ---\n');

%% 1. Gömülü Veri Setini Yükle ve Hazırla
fprintf('Veriler yükleniyor...\n');
[X, Y] = digitTrain4DArrayData;

% 28x28'lik resimleri düzleştirip 784 piksellik vektörlere çevir
X_vektor = reshape(X, [28*28, numel(Y)]);
Y_kategorik = dummyvar(Y)'; 

%% 2. Yapay Sinir Ağı Mimarisi Tasarımı (Pattern Recognition)
% Arayüzde seçtiğimiz gibi: 20 gizli nörona sahip bir ağ kuruyoruz
hiddenLayerSize = 20;
net = patternnet(hiddenLayerSize);

% Veri Bölme Oranları (%70 Eğitim, %15 Doğrulama, %15 Test)
net.divideParam.trainRatio = 70/100;
net.divideParam.valRatio = 15/100;
net.divideParam.testRatio = 15/100;

%% 3. Ağın Eğitilmesi
fprintf('Yapay Sinir Ağı eğitiliyor (Bu işlem birkaç saniye sürebilir)...\n');
[net, tr] = train(net, X_vektor, Y_kategorik);

%% 4. Model Başarısını Test Etme
fprintf('Eğitim bitti. Model test ediliyor...\n');
outputs = net(X_vektor);
errors = gsubtract(Y_kategorik, outputs);
performance = perform(net, Y_kategorik, outputs);

% Genel başarı yüzdesini hesapla
[~, t_idx] = max(Y_kategorik, [], 1);
[~, y_idx] = max(outputs, [], 1);
accuracy = sum(t_idx == y_idx) / numel(t_idx) * 100;

fprintf('--- Model Performansı ---\n');
fprintf('Ortalama Kare Hata (MSE): %.4f\n', performance);
fprintf('Genel Test Doğruluğu: %%.2f%%\n', accuracy);

%% 5. Grafiklerin Kodla Açılması
% Sunum için bu grafikleri kodla da çağırabiliriz:
plotconfusion(Y_kategorik, outputs);
plotroc(Y_kategorik, outputs);