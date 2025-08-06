"""
Script de test détaillé pour le support GPU de TensorFlow
Diagnostique les problèmes de détection GPU et CUDA
"""
import tensorflow as tf
import os

def test_gpu_availability():
    """
    Teste la disponibilité du GPU et affiche des informations détaillées
    """
    print("=" * 60)
    print("DIAGNOSTIC GPU TENSORFLOW")
    print("=" * 60)
    
    # Version TensorFlow
    print(f"Version TensorFlow: {tf.__version__}")
    print(f"CUDA construit dans TensorFlow: {tf.test.is_built_with_cuda()}")
    
    # Liste des appareils physiques
    print("\n--- APPAREILS PHYSIQUES ---")
    physical_devices = tf.config.list_physical_devices()
    for device in physical_devices:
        print(f"  - {device}")
    
    # GPUs spécifiquement
    print("\n--- GPUS DETECTES ---")
    gpus = tf.config.list_physical_devices('GPU')
    print(f"Nombre de GPUs détectés: {len(gpus)}")
    for i, gpu in enumerate(gpus):
        print(f"  GPU {i}: {gpu}")
    
    # Test de calcul sur GPU si disponible
    if gpus:
        print("\n--- TEST DE CALCUL GPU ---")
        try:
            with tf.device('/GPU:0'):
                a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
                b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
                c = tf.matmul(a, b)
                print("✓ Calcul GPU réussi:")
                print(f"  Résultat: {c}")
        except Exception as e:
            print(f"✗ Erreur lors du calcul GPU: {e}")
    else:
        print("\n--- AUCUN GPU DETECTE ---")
        print("Le calcul se fera sur CPU uniquement")
    
    # Variables d'environnement CUDA
    print("\n--- VARIABLES D'ENVIRONNEMENT CUDA ---")
    cuda_vars = ['CUDA_PATH', 'CUDA_HOME', 'CUDNN_PATH']
    for var in cuda_vars:
        value = os.environ.get(var, 'Non défini')
        print(f"  {var}: {value}")
    
    # Test de création d'un modèle simple
    print("\n--- TEST MODELE SIMPLE ---")
    try:
        model = tf.keras.Sequential([
            tf.keras.layers.Dense(10, activation='relu', input_shape=(5,)),
            tf.keras.layers.Dense(1, activation='sigmoid')
        ])
        model.compile(optimizer='adam', loss='binary_crossentropy')
        print("✓ Modèle créé avec succès")
        
        # Test avec des données factices
        import numpy as np
        X = np.random.random((100, 5))
        y = np.random.randint(2, size=(100, 1))
        
        # Entraînement d'une époque
        history = model.fit(X, y, epochs=1, verbose=0)
        print("✓ Entraînement réussi")
        
    except Exception as e:
        print(f"✗ Erreur lors de la création/entraînement du modèle: {e}")
    
    print("\n" + "=" * 60)

if __name__ == "__main__":
    test_gpu_availability()