import numpy as np
import random
from deap import base, creator, tools, algorithms
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd
import sys
import os
from datetime import datetime
import networkx as nx
import copy

# ============================================================================================================
# CLASSE POUR REDIRIGER LES SORTIES VERS FICHIER ET CONSOLE
# ============================================================================================================

class TeeOutput:
    """Classe pour rediriger stdout vers console et fichier simultanément."""
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'w', encoding='utf-8')
    
    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
    
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    
    def close(self):
        self.log.close()

# ============================================================================================================
# PARAMÈTRES COMMUNS À TOUTES LES INSTANCES
# ============================================================================================================

# Liste globale pour stocker toutes les figures à afficher à la fin
ALL_FIGURES = []

# Variable globale pour stocker le nom de l'instance courante
CURRENT_INSTANCE_NAME = ""

# Paramètres des algorithmes (communs)
COMMON_PARAMS = {
    "population_size": 50,
    "num_generations": 100,
    "NUM_RUNS": 30,
    "CROSSOVER_PROB": 0.8,
    "MUTATION_PROB": 0.2
}

# Paramètres de coûts (communs à toutes les instances)
COMMON_COSTS = {
    "cost_fixed": 0.8,
    "cost_variable": 0.02,
    "weight_full": 0.04395,
    "weight_empty": 0.025,
    "vehicle_capacity": 25,
    "V_f": 0.01653,
    "W_Curb": 16.2,
    "k": 5,
    "p11": 0.9,
    "p12": 0.1,
    "Mc": 0.02,
    "NewPC": 10,
    "b": 30,
    "Pc": 0.01
}

# ============================================================================================================
# DÉFINITION DES INSTANCES
# ============================================================================================================

INSTANCES = {
    "instance_1": {
        "N": 8,
        "Q": 25,
        "T": 4,
        "V": 2,
        "CL": [140, 10, 14, 16, 4, 6, 10, 12],
        "CE": [140, 10, 14, 16, 4, 6, 10, 12],
        "HL": [0.015, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035, 0.035],
        "HE": [0.01, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03, 0.03],
        "I0L": [70, 5, 14, 8, 2, 6, 5, 12],
        "I0E": [0, 5, 7, 8, 2, 3, 5, 6],
        "Distance": np.array([
            [0.0, 56.61, 53.15, 63.89, 33.54, 46.39, 56.6, 50.7],
            [56.61, 0.0, 6.32, 95.34, 31.14, 99.92, 82.57, 88.39],
            [53.15, 6.32, 0.0, 89.2, 25.5, 95.27, 83.6, 88.23],
            [63.89, 95.34, 89.2, 0.0, 64.94, 47.1, 119.0, 109.29],
            [33.54, 31.14, 25.5, 64.94, 0.0, 70.83, 79.43, 79.03],
            [46.39, 99.92, 95.27, 47.1, 70.83, 0.0, 86.83, 73.01],
            [56.6, 82.57, 83.6, 119.0, 79.43, 86.83, 0.0, 17.03],
            [50.7, 88.39, 88.23, 109.29, 79.03, 73.01, 17.03, 0.0]
        ]),
        "Demand": np.array([
            [0, 0, 0, 0],
            [5, 5, 5, 5],
            [7, 7, 7, 7],
            [8, 8, 8, 8],
            [2, 2, 2, 2],
            [3, 3, 3, 3],
            [5, 5, 5, 5],
            [6, 6, 6, 6]
        ]),
        "E": [0, 0, 0, 0, 0, 0, 0, 150],
        "L": [420, 100, 420, 420, 420, 420, 420, 250],
        "solution_gurobi": (779.97, 1385.88)
    }
}

# Variables globales pour l'instance courante
N = 8
NUM_CUSTOMERS = N - 1
Q = 25
T = 4
V = 2
CL = []
CE = []
HL = []
HE = []
I0L = []
I0E = []
Distance = None
Demand = None
E = []
L = []

# Paramètres de coûts (variables globales)
cost_fixed = COMMON_COSTS["cost_fixed"]
cost_variable = COMMON_COSTS["cost_variable"]
weight_full = COMMON_COSTS["weight_full"]
weight_empty = COMMON_COSTS["weight_empty"]
vehicle_capacity = COMMON_COSTS["vehicle_capacity"]
V_f = COMMON_COSTS["V_f"]
W_Curb = COMMON_COSTS["W_Curb"]
k = COMMON_COSTS["k"]
p11 = COMMON_COSTS["p11"]
p12 = COMMON_COSTS["p12"]
Mc = COMMON_COSTS["Mc"]
NewPC = COMMON_COSTS["NewPC"]
b = COMMON_COSTS["b"]
Pc = COMMON_COSTS["Pc"]

# Paramètres des algorithmes
population_size = COMMON_PARAMS["population_size"]
num_generations = COMMON_PARAMS["num_generations"]


def load_instance(instance_name):
    """
    Charge une instance spécifique et met à jour les variables globales.
    
    :param instance_name: Nom de l'instance à charger
    """
    global N, NUM_CUSTOMERS, Q, T, V, CL, CE, HL, HE, I0L, I0E, Distance, Demand, E, L, CURRENT_INSTANCE_NAME
    
    if instance_name not in INSTANCES:
        raise ValueError(f"Instance '{instance_name}' non trouvée. Instances disponibles: {list(INSTANCES.keys())}")
    
    instance = INSTANCES[instance_name]
    
    # Charger les paramètres de l'instance
    N = instance["N"]
    NUM_CUSTOMERS = N - 1
    Q = instance["Q"]
    T = instance["T"]
    V = instance["V"]
    CL = instance["CL"]
    CE = instance["CE"]
    HL = instance["HL"]
    HE = instance["HE"]
    I0L = instance["I0L"]
    I0E = instance["I0E"]
    Distance = instance["Distance"]
    Demand = instance["Demand"]
    E = instance["E"]
    L = instance["L"]
    CURRENT_INSTANCE_NAME = instance_name  # Stocker le nom de l'instance courante
    
    print(f"\n✅ Instance '{instance_name}' chargée avec succès")
    print(f"   Paramètres: N={N}, Q={Q}, T={T}, V={V}")
    print(f"   Solution Gurobi: {instance['solution_gurobi']}")


# Fenêtres de temps (initialisées avec instance_1)
E = [0, 0, 0, 0, 0, 0, 0, 150]
L = [420, 100, 420, 420, 420, 420, 420, 250]

# Fenêtres de temps
E = [0, 0, 0, 0, 0, 0, 0, 150]  # Ouverture
L = [420, 100, 420, 420, 420, 420, 420, 250]  # Fermeture

cost_fixed = 0.8  # Coût fixe par route
cost_variable = 0.02  # Coût variable par unité de poids par km
weight_full = 0.04395  # Poids d'une palette remplie
weight_empty = 0.025  # Poids d'une palette vide
vehicle_capacity = 25
V_f = 0.01653  # Volume factor
W_Curb = 16.2  # Vehicle curb weight
k = 5  # Conversion factor
p11 = 0.9
p12 = 0.1
Mc = 0.02  # Maintenance cost per pallet
NewPC = 10  # Cost for new pallets
b = 30  # Break time
Pc = 0.01  # Penalty cost per unit time

creator.create("FitnessMulti", base.Fitness, weights=(-1.0, -1.0))
creator.create("Individual", list, fitness=creator.FitnessMulti)

# Boîte à outils DEAP
toolbox = base.Toolbox()

def create_individual():
    solution = []  # Une liste pour représenter toutes les périodes
    stock_levels = {"full": I0L[:], "empty": I0E[:]}  # Niveaux initiaux de stock

    for t in range(T):  # Pour chaque période
        period_solution = []  # Solution pour une période
        clients = list(range(1, N))  # Liste des clients (1 à N-1)
        random.shuffle(clients)  # Mélanger les clients pour diversifier

        # Diviser les clients en groupes pour chaque véhicule
        num_clients_per_vehicle = len(clients) // V
        client_groups = [
            clients[i * num_clients_per_vehicle:(i + 1) * num_clients_per_vehicle]
            for i in range(V)
        ]

        for v in range(V):  # Pour chaque véhicule
            route = [0]  # Début de la route au dépôt
            quantities = []  # Quantités livrées et ramassées pour ce véhicule
            total_quantity = 0  # Quantité totale transportée
            current_time = 0  # Heure actuelle au début de la route
            assigned_clients = client_groups[v]
            visited_clients = set()  # Suivi des clients déjà visités

            while assigned_clients:
                next_client = None
                min_arrival_time = float('inf')

                for n in assigned_clients:
                    # Temps de trajet
                    travel_time = (Distance[route[-1], n] / 50) * 60  # Temps en minutes
                    arrival_time = current_time + travel_time

                    # Ajuster l'heure d'arrivée si nécessaire
                    if arrival_time < E[n]:
                        arrival_time = E[n]  # Attendre jusqu'à l'ouverture de la fenêtre
                    if arrival_time > L[n]:  # Fenêtre de temps non respectée
                        continue

                    # Vérification des quantités
                    demand = Demand[n, t]
                    delivery = max(0, min(demand, stock_levels["full"][0]))
                    pickup = max(0, min(stock_levels["empty"][n], Q - total_quantity - delivery))

                    if delivery + pickup + total_quantity > Q:  # Dépassement de capacité
                        continue

                    # Si tout est valide, sélectionnez ce client
                    if arrival_time < min_arrival_time:
                        next_client = n
                        min_arrival_time = arrival_time

                if next_client is None:  # Aucun client ne peut être visité dans cette période
                    break

                # Mise à jour de la route, des quantités et des stocks
                route.append(next_client)
                demand = Demand[next_client, t]
                delivery = max(0, min(demand, stock_levels["full"][0]))
                pickup = max(0, min(stock_levels["empty"][next_client], Q - total_quantity - delivery))

                stock_levels["full"][next_client] += delivery - demand
                stock_levels["empty"][next_client] += demand - delivery

                stock_levels["full"][next_client] = min(max(stock_levels["full"][next_client], 0), CL[next_client])
                stock_levels["empty"][next_client] = min(max(stock_levels["empty"][next_client], 0), CE[next_client])

                total_quantity += delivery + pickup
                quantities.append((delivery, pickup))
                assigned_clients.remove(next_client)
                current_time = min_arrival_time + 10  # Ajouter un temps fixe pour les opérations au client

            route.append(0)  # Retour au dépôt
            vehicle_solution = {"route": route, "quantities": quantities}
            period_solution.append(vehicle_solution)

        solution.append(period_solution)

    return solution

toolbox.register("individual", tools.initIterate, creator.Individual, create_individual)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)

def calculate_total_cost(individual):
    total_transport_cost = 0  # Coût total de transport
    total_inventory_cost = 0  # Coût total d'inventaire
    total_penalty_cost = 0  # Coût total de pénalité
    total_maintenance_cost = 0  # Coût total de maintenance
    total_new_rti_cost = 0  # Coût total des nouvelles palettes

    # Niveaux de stock initiaux (copie des stocks de départ)
    stock_levels = {
        "full": I0L[:],  # Palettes remplies
        "empty": I0E[:]  # Palettes vides
    }

    for t, period_solution in enumerate(individual):  # Pour chaque période
        period_delivered = [0] * N  # Quantité totale livrée à chaque nœud pendant la période
        period_returned = [0] * N  # Quantité totale retournée de chaque nœud pendant la période
        new_rti_bought = 0  # Quantité de nouvelles palettes achetées pour cette période
        # Calcul des nouvelles palettes achetées pour cette période
        for i in range(N):
            # Quantité de palettes nécessaires pour satisfaire la demande
            demand_fulfilled = max(0, Demand[i, t] - stock_levels["full"][i])

            if i == 0:  # Pour le dépôt, les palettes supplémentaires doivent être achetées
                new_rti_bought += demand_fulfilled

        # Ajouter le coût des nouvelles palettes pour cette période
        total_new_rti_cost += new_rti_bought * NewPC

        # Calcul des coûts de transport pour cette période
        for v, vehicle_solution in enumerate(period_solution):  # Pour chaque véhicule
            route = vehicle_solution["route"]
            quantities = vehicle_solution["quantities"]
            total_driving_time = 0  # Temps de conduite total pour ce véhicule

            for i in range(len(route) - 1):  # Parcourir les arcs de la route
                node_from = route[i]
                node_to = route[i + 1]
                distance = Distance[node_from, node_to]  # Distance entre les nœuds

                # Quantités transportées sur cet arc
                if i > 0:  # Pour tous les arcs sauf le premier (départ du dépôt)
                    delivery, pickup = quantities[i - 1]  # Quantités livrées et ramassées au nœud précédent
                else:
                    delivery, pickup = (0, 0)  # Pas de livraison ou ramassage au départ du dépôt

                # Vérification de la contrainte de capacité
                if delivery + pickup > Q:
                    print(f"Contrainte violée : capacité du véhicule dépassée ({delivery + pickup} > {Q}) sur l'arc {node_from} -> {node_to}.")
                    # Retourner un coût très élevé pour signaler une solution invalide
                    return float('inf')

                # Mettre à jour les quantités livrées et retournées
                period_delivered[node_to] += delivery
                period_returned[node_to] += pickup

                # Poids total transporté sur cet arc
                weight_transported = (delivery * weight_full) + (pickup * weight_empty)

                # Coût fixe pour cet arc
                fixed_cost = cost_fixed

                # Coût variable pour cet arc
                variable_cost = cost_variable * weight_transported

                # Coût total pour cet arc
                arc_cost = (fixed_cost + variable_cost) * distance

                # Ajouter le coût de l'arc au coût total de transport
                total_transport_cost += arc_cost

                # Calcul du temps de conduite pour cet arc (en minutes)
                travel_time = (distance / 50) * 60
                total_driving_time += travel_time

                # Ajouter le temps de conduite de ce véhicule au coût de pénalité
            total_penalty_cost += total_driving_time * Pc


            # Calcul du coût de maintenance (quantité remplie depuis le dépôt)
            for i, (delivery, _) in enumerate(quantities):
                if route[i] == 0:  # Si l'origine est le dépôt
                    total_maintenance_cost += delivery * Mc

        # Mise à jour des niveaux de stock après la période
        for i in range(N):  # Pour chaque nœud (clients et dépôt)
            if i == 0:  # Mise à jour pour le dépôt
                stock_levels["full"][i] = stock_levels["full"][i] - sum(period_delivered)
                stock_levels["empty"][i] = stock_levels["empty"][i] + sum(period_returned)
            else:  # Mise à jour pour les clientset cette contra
                stock_levels["full"][i] = stock_levels["full"][i] + period_delivered[i] - Demand[i, t]
                stock_levels["empty"][i] = stock_levels["empty"][i] + Demand[i, t] - period_returned[i]

            # Vérifier les limites de capacité des stocks
            stock_levels["full"][i] = min(max(stock_levels["full"][i], 0), CL[i])
            stock_levels["empty"][i] = min(max(stock_levels["empty"][i], 0), CE[i])

        # Calcul du coût d'inventaire pour cette période
        for i in range(N):
            # Coût d'inventaire pour les palettes remplies
            inventory_cost_full = stock_levels["full"][i] * HL[i]

            # Coût d'inventaire pour les palettes vides
            inventory_cost_empty = stock_levels["empty"][i] * HE[i]

            # Ajouter au coût total d'inventaire
            total_inventory_cost += inventory_cost_full + inventory_cost_empty

    # Retourner le coût total (transport + inventaire)
    return total_transport_cost + total_inventory_cost + total_penalty_cost + total_maintenance_cost + total_new_rti_cost


def calculate_cost_breakdown(individual):
    """
    Calcule la décomposition détaillée du coût total.
    Retourne un dictionnaire avec chaque composant du coût.
    
    :param individual: Solution (liste de périodes avec routes et quantités)
    :return: Dictionnaire avec breakdown = {
        'total': coût total,
        'transport': coût de transport,
        'inventory': coût d'inventaire,
        'penalty': coût de pénalité (temps),
        'maintenance': coût de maintenance,
        'new_rti': coût des nouvelles palettes,
        'by_period': détail par période,
        'by_component_percent': pourcentage de chaque composant
    }
    """
    total_transport_cost = 0
    total_inventory_cost = 0
    total_penalty_cost = 0
    total_maintenance_cost = 0
    total_new_rti_cost = 0
    
    # Détail par période
    period_breakdown = []
    
    stock_levels = {
        "full": I0L[:],
        "empty": I0E[:]
    }
    
    for t, period_solution in enumerate(individual):
        period_transport = 0
        period_inventory = 0
        period_penalty = 0
        period_maintenance = 0
        period_new_rti = 0
        
        period_delivered = [0] * N
        period_returned = [0] * N
        new_rti_bought = 0
        
        # Coût des nouvelles palettes
        for i in range(N):
            demand_fulfilled = max(0, Demand[i, t] - stock_levels["full"][i])
            if i == 0:
                new_rti_bought += demand_fulfilled
        
        period_new_rti += new_rti_bought * NewPC
        total_new_rti_cost += period_new_rti
        
        # Coûts de transport et pénalité
        for v, vehicle_solution in enumerate(period_solution):
            route = vehicle_solution["route"]
            quantities = vehicle_solution["quantities"]
            total_driving_time = 0
            
            for i in range(len(route) - 1):
                node_from = route[i]
                node_to = route[i + 1]
                distance = Distance[node_from, node_to]
                
                if i > 0:
                    delivery, pickup = quantities[i - 1]
                else:
                    delivery, pickup = (0, 0)
                
                period_delivered[node_to] += delivery
                period_returned[node_to] += pickup
                
                weight_transported = (delivery * weight_full) + (pickup * weight_empty)
                fixed_cost = cost_fixed
                variable_cost = cost_variable * weight_transported
                arc_cost = (fixed_cost + variable_cost) * distance
                
                period_transport += arc_cost
                total_transport_cost += arc_cost
                
                travel_time = (distance / 50) * 60
                total_driving_time += travel_time
            
            period_penalty += total_driving_time * Pc
            total_penalty_cost += total_driving_time * Pc
            
            # Coût de maintenance
            for i, (delivery, _) in enumerate(quantities):
                if route[i] == 0:
                    period_maintenance += delivery * Mc
                    total_maintenance_cost += delivery * Mc
        
        # Mise à jour des stocks
        for i in range(N):
            if i == 0:
                stock_levels["full"][i] = stock_levels["full"][i] - sum(period_delivered)
                stock_levels["empty"][i] = stock_levels["empty"][i] + sum(period_returned)
            else:
                stock_levels["full"][i] = stock_levels["full"][i] + period_delivered[i] - Demand[i, t]
                stock_levels["empty"][i] = stock_levels["empty"][i] + Demand[i, t] - period_returned[i]
            
            stock_levels["full"][i] = min(max(stock_levels["full"][i], 0), CL[i])
            stock_levels["empty"][i] = min(max(stock_levels["empty"][i], 0), CE[i])
        
        # Coût d'inventaire
        for i in range(N):
            inventory_cost_full = stock_levels["full"][i] * HL[i]
            inventory_cost_empty = stock_levels["empty"][i] * HE[i]
            period_inventory += inventory_cost_full + inventory_cost_empty
            total_inventory_cost += inventory_cost_full + inventory_cost_empty
        
        # Ajouter au détail par période
        period_total = period_transport + period_inventory + period_penalty + period_maintenance + period_new_rti
        period_breakdown.append({
            'period': t + 1,
            'transport': period_transport,
            'inventory': period_inventory,
            'penalty': period_penalty,
            'maintenance': period_maintenance,
            'new_rti': period_new_rti,
            'total': period_total
        })
    
    # Coût total
    total_cost = total_transport_cost + total_inventory_cost + total_penalty_cost + total_maintenance_cost + total_new_rti_cost
    
    # Calcul des pourcentages
    if total_cost > 0:
        transport_percent = (total_transport_cost / total_cost) * 100
        inventory_percent = (total_inventory_cost / total_cost) * 100
        penalty_percent = (total_penalty_cost / total_cost) * 100
        maintenance_percent = (total_maintenance_cost / total_cost) * 100
        new_rti_percent = (total_new_rti_cost / total_cost) * 100
    else:
        transport_percent = inventory_percent = penalty_percent = maintenance_percent = new_rti_percent = 0
    
    return {
        'total': total_cost,
        'transport': total_transport_cost,
        'inventory': total_inventory_cost,
        'penalty': total_penalty_cost,
        'maintenance': total_maintenance_cost,
        'new_rti': total_new_rti_cost,
        'by_period': period_breakdown,
        'by_component_percent': {
            'transport': transport_percent,
            'inventory': inventory_percent,
            'penalty': penalty_percent,
            'maintenance': maintenance_percent,
            'new_rti': new_rti_percent
        }
    }


def calculate_social_impact(individual, max_driving_time=180, max_daily_driving=None):
    """
    Calcule l'impact social pour un individu, en tenant compte des contraintes :
    - Les pauses (\( B_v \)) sont prises uniquement sur les nœuds intermédiaires.
    - Une pause est ajoutée si le temps de conduite dépasse \( max_driving_time \).
    - Pas de pauses au dernier client avant le dépôt.
    - Le temps de conduite quotidien ne doit pas dépasser \( max_daily_driving \).
    - CONTRAINTE EXCLUSIVE : Chaque route utilise SOIT des pauses (B_v) SOIT un conducteur additionnel (D_v=2).
    
    La formule de l'impact social est :
    p11 * (total_driving_time + total_rest_time) + p12 * total_drivers
    """
    if max_daily_driving is None:
        max_daily_driving = max(L)  # Utiliser le maximum des fenêtres de temps si aucune limite n'est fournie

    total_driving_time = 0  # Temps de conduite total
    total_drivers = 0  # Nombre total de conducteurs
    total_breaks = 0  # Nombre total de pauses (B_v)

    for t, period_solution in enumerate(individual):  # Pour chaque période
        for v, vehicle_solution in enumerate(period_solution):  # Pour chaque véhicule
            route = vehicle_solution["route"]
            
            # Calculer le temps de conduite total pour cette route
            total_route_driving_time = 0
            for i in range(len(route) - 1):
                node_from = route[i]
                node_to = route[i + 1]
                distance = Distance[node_from, node_to]
                segment_time = (distance / 50) * 60
                total_route_driving_time += segment_time
            
            # CONTRAINTE EXCLUSIVE : Choisir entre pauses OU conducteur additionnel
            # Option 1 : Pauses (si temps de conduite > max_driving_time)
            # Option 2 : Conducteur additionnel (si temps > max_daily_driving)
            
            # Vérifier si l'option a déjà été choisie dans vehicle_solution
            if "social_option" in vehicle_solution:
                social_option = vehicle_solution["social_option"]  # "breaks" ou "additional_driver"
            else:
                # Décision automatique basée sur le temps de conduite
                if total_route_driving_time > max_daily_driving:
                    # Si dépasse la limite quotidienne, conducteur additionnel obligatoire
                    social_option = "additional_driver"
                elif total_route_driving_time > max_driving_time:
                    # Si dépasse seulement le temps de conduite continu, pauses
                    social_option = "breaks"
                else:
                    # Pas besoin d'option sociale
                    social_option = "none"
                vehicle_solution["social_option"] = social_option
            
            # Initialisation des variables
            B_v = 0  # Compteur de pauses pour ce véhicule
            D_v = 1  # Nombre de conducteurs par défaut
            driving_time = 0  # Temps de conduite accumulé
            
            # Appliquer l'option choisie
            if social_option == "breaks":
                # Option 1 : Utiliser des pauses, D_v reste à 1
                D_v = 1
                # Calcul des pauses nécessaires
                for i in range(len(route) - 1):
                    node_from = route[i]
                    node_to = route[i + 1]
                    distance = Distance[node_from, node_to]
                    segment_time = (distance / 50) * 60
                    driving_time += segment_time

                    # Vérifier si une pause est nécessaire
                    # Contrainte : Chaque nœud peut être un arrêt de repos, SAUF le nœud juste avant le dépôt
                    # route[i+1] est le nœud où nous venons d'arriver
                    # Si i+1 < len(route)-1, alors route[i+1] n'est pas le dernier nœud (qui précède le dépôt)
                    if driving_time >= max_driving_time and i + 1 < len(route) - 1:
                        # Pause au nœud actuel (qui n'est pas le nœud juste avant le dépôt)
                        B_v += 1
                        driving_time = 0  # Réinitialiser le temps de conduite après la pause
            
            elif social_option == "additional_driver":
                # Option 2 : Utiliser un conducteur additionnel, pas de pauses
                D_v = 2
                B_v = 0  # Pas de pauses avec conducteur additionnel
                driving_time = total_route_driving_time
            
            else:
                # Aucune option sociale nécessaire
                D_v = 1
                B_v = 0
                driving_time = total_route_driving_time

            # Vérifier si le temps de conduite total dépasse la limite quotidienne
            if driving_time > max_daily_driving:
                print(
                    f"⚠️ Erreur : Le temps de conduite quotidien pour le véhicule {v + 1} dans la période {t + 1} "
                    f"dépasse la limite autorisée ({driving_time:.2f} min > {max_daily_driving} min)."
                )
                driving_time = max_daily_driving  # Tronquer le temps de conduite à la limite

            # Ajouter le temps de conduite total
            total_driving_time += driving_time

            # Ajouter le nombre total de pauses
            total_breaks += B_v

            # Ajouter le nombre de conducteurs pour ce véhicule
            total_drivers += D_v

    # Calcul du temps total de repos (en fonction des pauses)
    total_rest_time = total_breaks * b

    # Calcul de l'impact social sans normalisation
    social_impact = p11 * (total_driving_time + total_rest_time) + p12 * total_drivers

    return social_impact


#*******************************************************************************
#Evaluation des objectifs
#*******************************************************************************
# Fonction d'évaluation simplifiée
def evaluate(individual):
    # Objectif 1 : Calcul du coût total
    cost = calculate_total_cost(individual)

    # Objectif 2 : Impact social (temps de conduite, pauses, conducteurs)
    social_impact = calculate_social_impact(individual)
    
    # Retourner les deux objectifs (coût et social)
    return cost, social_impact

# Enregistrer la fonction d'évaluation dans DEAP
toolbox.register("evaluate", evaluate)

def cxTwoPoint(ind1, ind2):
    """
    Croisement en deux points pour NSGA-II avec DEAP.
    """
    if len(ind1) < 2:
        return ind1, ind2
    
    cxpoint1 = random.randint(1, len(ind1))
    cxpoint2 = random.randint(1, len(ind1) - 1)
    if cxpoint2 >= cxpoint1:
        cxpoint2 += 1
    else:
        cxpoint1, cxpoint2 = cxpoint2, cxpoint1

    ind1[cxpoint1:cxpoint2], ind2[cxpoint1:cxpoint2] = \
        ind2[cxpoint1:cxpoint2], ind1[cxpoint1:cxpoint2]

    return ind1, ind2


def mutSwapRoutes(individual, indpb=0.2):
    """
    Mutation par permutation de nœuds dans les routes.
    """
    for t, period_solution in enumerate(individual):
        for v, vehicle_solution in enumerate(period_solution):
            if random.random() < indpb:
                route = vehicle_solution['route']
                if len(route) > 3:  # Au moins 2 nœuds entre le dépôt de départ et d'arrivée
                    idx = range(1, len(route) - 1)
                    i1, i2 = random.sample(idx, 2)
                    route[i1], route[i2] = route[i2], route[i1]

    return individual,


# Enregistrer les opérateurs génétiques DEAP
toolbox.register("mate", cxTwoPoint)
toolbox.register("mutate", mutSwapRoutes, indpb=0.2)
toolbox.register("select", tools.selNSGA2)

def reevaluate_population(population):
    """
    Réévalue les individus invalides d'une population.

    :param population: Liste des individus de la population.
    """
    invalid_ind = [ind for ind in population if not ind.fitness.valid]
    fitnesses = map(toolbox.evaluate, invalid_ind)
    for ind, fit in zip(invalid_ind, fitnesses):
        ind.fitness.values = fit



def afficher_tableau_pareto_global(pareto_front):
    """
    Affiche un tableau récapitulatif de toutes les solutions du front de Pareto global
    avec leurs valeurs d'objectifs (coût total, impact social).
    
    :param pareto_front: Front de Pareto global contenant toutes les solutions non dominées.
    """
    print("\n" + "=" * 80)
    print("=== Tableau Récapitulatif - Front de Pareto Global ===")
    print("=" * 80)
    print(f"{'Solution':<12}{'Total Costs':<20}{'Driver Well-being':<20}")
    print("=" * 80)
    
    for i, solution in enumerate(pareto_front, 1):
        cost, social_impact = solution.fitness.values
        print(f"{i:<12}{cost:<20.2f}{social_impact:<20.2f}")
    
    print("=" * 80)
    print(f"Nombre total de solutions non dominées : {len(pareto_front)}")
    print("=" * 80)




def construire_front_pareto_global(all_populations):
    """
    Construit le front de Pareto global à partir de toutes les populations des simulations.
    :param all_populations: Liste de toutes les populations combinées.
    :return: Front de Pareto global (solutions non dominées).
    """
    global_pareto_front = tools.ParetoFront()

    # Aplatir la liste de toutes les populations
    all_individuals = [ind for pop in all_populations for ind in pop]

    # Mettre à jour le front de Pareto global avec tous les individus
    global_pareto_front.update(all_individuals)
    return global_pareto_front

def visualiser_pareto_separe(population, pareto_front, algorithm_name="", instance_name=""):
    """
    Crée un graphique "coût vs social" en séparant les solutions dominées et non dominées.
    La figure est stockée globalement au lieu d'être affichée immédiatement.

    :param population: Liste de tous les individus.
    :param pareto_front: Front de Pareto (solutions non dominées).
    :param algorithm_name: Nom de l'algorithme (NSGA-II)
    :param instance_name: Nom de l'instance
    """
    global ALL_FIGURES
    
    # Séparer les solutions dominées et non dominées
    dominated = [ind for ind in population if ind not in pareto_front]
    non_dominated = [ind for ind in pareto_front]

    # Extraire les points fitness pour les dominés et non dominées
    dominated_points = np.array([ind.fitness.values for ind in dominated])
    pareto_points = np.array([ind.fitness.values for ind in non_dominated])
    
    # Titre principal
    title_prefix = f"{algorithm_name} - {instance_name}" if algorithm_name and instance_name else ""

    # Coût vs Impact Social (index 0=cost, 1=social)
    fig = plt.figure(figsize=(10, 7))
    if len(dominated_points) > 0:
        plt.scatter(dominated_points[:, 0], dominated_points[:, 1], c='red', label="Dominated solutions", alpha=0.6, s=50)
    if len(pareto_points) > 0:
        plt.scatter(pareto_points[:, 0], pareto_points[:, 1], c='blue', label="Pareto front", s=150, edgecolors='black', linewidths=1.5)
    plt.xlabel("Total costs", fontsize=14, fontweight='bold')
    plt.ylabel("Driver well-being (Social Impact)", fontsize=14, fontweight='bold')
    title = "Cost vs Social Impact - Pareto Front"
    if title_prefix:
        title = f"{title_prefix}\n{title}"
    plt.title(title, fontsize=16, fontweight='bold')
    plt.legend(fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    ALL_FIGURES.append((fig, f"{title_prefix} - Cost vs Social Impact"))

def visualiser_pareto_2d(population, pareto_front, algorithm_name="", instance_name=""):
    """
    Crée le front de Pareto en 2D avec les deux objectifs (coût et social).
    Note: Cette fonction est maintenant équivalente à visualiser_pareto_separe mais garde le nom pour compatibilité.
    
    :param population: Liste de tous les individus.
    :param pareto_front: Front de Pareto (solutions non dominées).
    :param algorithm_name: Nom de l'algorithme (NSGA-II)
    :param instance_name: Nom de l'instance
    """
    # Pour un problème bi-objectif, on réutilise la visualisation 2D
    visualiser_pareto_separe(population, pareto_front, algorithm_name, instance_name)



def trouver_meilleure_solution_pareto(global_pareto_front):
    """
    Sélectionne la meilleure solution sur le front de Pareto global en suivant un ordre de priorité :
    1. Minimiser le coût.
    2. Minimiser l'impact social.

    :param global_pareto_front: Front de Pareto global.
    :return: La meilleure solution et ses valeurs d'objectifs.
    """
    # Trier les individus selon la priorité : coût -> impact social
    best_individual = sorted(
        global_pareto_front,
        key=lambda ind: (ind.fitness.values[0],  # Coût
                         ind.fitness.values[1])   # Impact social
    )[0]  # La première solution est la meilleure

    # Retourner la meilleure solution et ses valeurs d'objectifs
    return best_individual, best_individual.fitness.values


def afficher_decomposition_cout(breakdown, approach_name="", instance_name=""):
    """
    Affiche la décomposition détaillée du coût total.
    
    :param breakdown: Dictionnaire retourné par calculate_cost_breakdown()
    :param approach_name: Nom de l'approche (ex: 'NSGA-II')
    :param instance_name: Nom de l'instance
    """
    print("\n" + "="*100)
    if approach_name and instance_name:
        print(f"💰 DÉCOMPOSITION DU COÛT - {approach_name} ({instance_name})")
    else:
        print("💰 DÉCOMPOSITION DU COÛT")
    print("="*100)
    
    # Afficher les composants principaux
    print(f"\n📊 RÉSUMÉ PAR COMPOSANT:")
    print(f"  • Coût de Transport       : {breakdown['transport']:>15,.2f} ({breakdown['by_component_percent']['transport']:>6.2f}%)")
    print(f"  • Coût d'Inventaire       : {breakdown['inventory']:>15,.2f} ({breakdown['by_component_percent']['inventory']:>6.2f}%)")
    print(f"  • Coût de Pénalité (temps): {breakdown['penalty']:>15,.2f} ({breakdown['by_component_percent']['penalty']:>6.2f}%)")
    print(f"  • Coût de Maintenance     : {breakdown['maintenance']:>15,.2f} ({breakdown['by_component_percent']['maintenance']:>6.2f}%)")
    print(f"  • Coût des Nouvelles RTI  : {breakdown['new_rti']:>15,.2f} ({breakdown['by_component_percent']['new_rti']:>6.2f}%)")
    print(f"  {'─'*70}")
    print(f"  • COÛT TOTAL              : {breakdown['total']:>15,.2f}")
    
    # Afficher le détail par période
    print(f"\n📅 DÉTAIL PAR PÉRIODE:")
    print(f"{'Période':<10} {'Transport':<15} {'Inventaire':<15} {'Pénalité':<15} {'Maintenance':<15} {'RTI':<15} {'Total':<15}")
    print("─"*100)
    
    for period_data in breakdown['by_period']:
        print(f"{period_data['period']:<10.0f} "
              f"{period_data['transport']:<15,.2f} "
              f"{period_data['inventory']:<15,.2f} "
              f"{period_data['penalty']:<15,.2f} "
              f"{period_data['maintenance']:<15,.2f} "
              f"{period_data['new_rti']:<15,.2f} "
              f"{period_data['total']:<15,.2f}")
    
    print("="*100)


def generate_cost_breakdown_comparison(results_dict):
    """
    Génère un tableau comparatif de la décomposition des coûts pour les 3 approches.
    
    :param results_dict: Dictionnaire avec les résultats de toutes les instances
    """
    print("\n" + "▬"*120)
    print("💰 TABLEAU COMPARATIF : DÉCOMPOSITION DES COÛTS PAR APPROCHE")
    print("▬"*120)
    
    comparison_data = []
    
    for instance_name, results in results_dict.items():
        # Récupérer les meilleures solutions
        nsga2_sol = results['nsga2']['best_solution']
        lns_sol = results['nsga2_lns_mip']['best_solution']
        decomp_sol = results['nsga2_decomposition']['best_solution']
        
        # Calculer les décompositions
        nsga2_breakdown = calculate_cost_breakdown(nsga2_sol)
        lns_breakdown = calculate_cost_breakdown(lns_sol)
        decomp_breakdown = calculate_cost_breakdown(decomp_sol)
        
        # Ajouter au tableau (par composant)
        comparison_data.append({
            'Instance': instance_name,
            'Approche': 'NSGA-II',
            'Transport': f"{nsga2_breakdown['transport']:.2f}",
            'Inventaire': f"{nsga2_breakdown['inventory']:.2f}",
            'Pénalité': f"{nsga2_breakdown['penalty']:.2f}",
            'Maintenance': f"{nsga2_breakdown['maintenance']:.2f}",
            'Nouvelles RTI': f"{nsga2_breakdown['new_rti']:.2f}",
            'Coût Total': f"{nsga2_breakdown['total']:.2f}"
        })
        
        comparison_data.append({
            'Instance': instance_name,
            'Approche': 'NSGA-II + LNS-MIP',
            'Transport': f"{lns_breakdown['transport']:.2f}",
            'Inventaire': f"{lns_breakdown['inventory']:.2f}",
            'Pénalité': f"{lns_breakdown['penalty']:.2f}",
            'Maintenance': f"{lns_breakdown['maintenance']:.2f}",
            'Nouvelles RTI': f"{lns_breakdown['new_rti']:.2f}",
            'Coût Total': f"{lns_breakdown['total']:.2f}"
        })
        
        comparison_data.append({
            'Instance': instance_name,
            'Approche': 'NSGA-II + Décomposition',
            'Transport': f"{decomp_breakdown['transport']:.2f}",
            'Inventaire': f"{decomp_breakdown['inventory']:.2f}",
            'Pénalité': f"{decomp_breakdown['penalty']:.2f}",
            'Maintenance': f"{decomp_breakdown['maintenance']:.2f}",
            'Nouvelles RTI': f"{decomp_breakdown['new_rti']:.2f}",
            'Coût Total': f"{decomp_breakdown['total']:.2f}"
        })
    
    df = pd.DataFrame(comparison_data)
    print("\n" + df.to_string(index=False))
    print("\n" + "▬"*120)
    
    return df


def calculer_gap_multi_objectifs(solution_deap, solution_gurobi):
    """
    Calcule le gap relatif pour chaque objectif (coût, impact social).

    :param solution_deap: Tuple des objectifs (coût total, impact social) pour la solution DEAP.
    :param solution_gurobi: Tuple des objectifs (coût total, impact social) pour la solution Gurobi.
    :return: Tuple des gaps (gap coût, gap impact social).
    """
    gap_obj1 = (solution_deap[0] - solution_gurobi[0]) / solution_gurobi[0] * 100  # Gap pour le coût total
    gap_obj2 = (solution_deap[1] - solution_gurobi[1]) / solution_gurobi[1] * 100  # Gap pour l'impact social
    return gap_obj1, gap_obj2


def multiple_runs_nsga2(num_runs=10):
    """
    Effectue plusieurs simulations indépendantes avec NSGA-II.

    :param num_runs: Nombre de simulations à exécuter.
    :return: Tuple contenant :
        - all_populations : Liste de toutes les populations finales.
        - all_pareto_fronts : Liste des fronts de Pareto pour chaque simulation.
    """
    all_pareto_fronts = []
    all_populations = []

    for run in range(num_runs):
        print(f"\n=== Simulation NSGA-II {run + 1}/{num_runs} ===")

        # Initialisation de la population
        pop = toolbox.population(n=population_size)

        # Évaluation initiale
        fitnesses = list(map(toolbox.evaluate, pop))
        for ind, fit in zip(pop, fitnesses):
            ind.fitness.values = fit

        # Statistiques
        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", np.mean, axis=0)
        stats.register("std", np.std, axis=0)
        stats.register("min", np.min, axis=0)
        stats.register("max", np.max, axis=0)

        # Exécution de l'algorithme NSGA-II avec DEAP
        pop, logbook = algorithms.eaMuPlusLambda(
            pop, 
            toolbox, 
            mu=population_size,
            lambda_=population_size,
            cxpb=0.8,
            mutpb=0.2,
            ngen=num_generations,
            stats=stats,
            verbose=False
        )

        # Stocker la population finale
        all_populations.append(pop[:])

        # Construire le front de Pareto
        pareto_front = tools.ParetoFront()
        pareto_front.update(pop)
        all_pareto_fronts.append(pareto_front)

        print(f"Simulation NSGA-II {run + 1} : Front de Pareto contient {len(pareto_front)} solutions.")

    return all_populations, all_pareto_fronts


# ============================================================================================================
# MATHEURISTIQUE : LNS + GUROBI (Archetti & Speranza, 2014)
# ============================================================================================================

try:
    from gurobipy import Model, GRB, quicksum
    GUROBI_AVAILABLE = True
except ImportError:
    GUROBI_AVAILABLE = False
    print("⚠️ Gurobi non disponible. La matheuristique LNS-MIP ne pourra pas être utilisée.")

import copy

class LNS_MIP_Matheuristic:
    """
    Matheuristique basée sur Large Neighborhood Search + MIP
    Inspirée de Archetti & Speranza (2014) - "A survey on matheuristics for routing problems"
    
    Principe:
    1. NSGA-II génère une solution initiale
    2. DESTROY: Retirer k% des clients de la solution
    3. REPAIR avec Gurobi: Réinsérer optimalement ces clients
    4. Accepter si amélioration (au moins un objectif)
    """
    
    def __init__(self, destruction_rate=0.3, time_limit=30, max_iterations=5):
        """
        Args:
            destruction_rate: Pourcentage de clients à retirer (0.2-0.4 recommandé)
            time_limit: Limite de temps Gurobi par réparation (secondes)
            max_iterations: Nombre d'itérations LNS
        """
        self.destruction_rate = destruction_rate
        self.time_limit = time_limit
        self.max_iterations = max_iterations
        
    def destroy(self, individual, seed=None):
        """
        Phase DESTROY: Retire aléatoirement des clients de la solution.
        
        Args:
            individual: Solution NSGA-II à détruire partiellement
            seed: Seed pour reproductibilité
            
        Returns:
            destroyed_solution: Solution partielle
            removed_clients: Liste des clients retirés {(client, period)}
        """
        if seed is not None:
            random.seed(seed)
        
        destroyed_solution = copy.deepcopy(individual)
        removed_clients = []
        
        # Calculer le nombre de clients à retirer
        total_clients = sum(len(set(vehicle["route"]) - {0}) 
                           for period in individual 
                           for vehicle in period)
        num_to_remove = max(1, int(total_clients * self.destruction_rate))
        
        # Retirer aléatoirement des clients
        clients_removed = 0
        attempts = 0
        max_attempts = total_clients * 3  # Éviter boucle infinie
        
        while clients_removed < num_to_remove and attempts < max_attempts:
            attempts += 1
            # Choisir une période et un véhicule aléatoires
            t = random.randint(0, len(destroyed_solution) - 1)
            v = random.randint(0, len(destroyed_solution[t]) - 1)
            route = destroyed_solution[t][v]["route"]
            
            # Retirer un client (pas le dépôt)
            if len(route) > 2:  # Au moins un client entre les dépôts
                client_indices = [i for i in range(1, len(route) - 1)]
                if client_indices:
                    idx = random.choice(client_indices)
                    removed_client = route.pop(idx)
                    removed_clients.append((removed_client, t))
                    
                    # Retirer aussi les quantités associées
                    if idx - 1 < len(destroyed_solution[t][v]["quantities"]):
                        destroyed_solution[t][v]["quantities"].pop(idx - 1)
                    
                    clients_removed += 1
        
        return destroyed_solution, removed_clients
    
    def repair_with_gurobi(self, destroyed_solution, removed_clients):
        """
        Phase REPAIR: Utilise Gurobi pour réinsérer optimalement les clients retirés.
        
        Args:
            destroyed_solution: Solution partielle
            removed_clients: Clients à réinsérer [(client, period), ...]
            
        Returns:
            repaired_solution: Solution complète optimisée
        """
        if not GUROBI_AVAILABLE or not removed_clients:
            return None
        
        try:
            # Créer le modèle Gurobi
            model = Model("LNS_Repair")
            model.setParam('OutputFlag', 0)
            model.setParam('TimeLimit', self.time_limit)
            model.setParam('MIPGap', 0.05)
            
            # Variables de décision pour les clients retirés
            # x[c,t,v,pos] = 1 si client c est inséré dans route du véhicule v à la position pos dans période t
            insertion_vars = {}
            for client, period in removed_clients:
                for v in range(V):
                    max_pos = len(destroyed_solution[period][v]["route"])
                    for pos in range(1, max_pos):  # Positions entre dépôts
                        insertion_vars[(client, period, v, pos)] = model.addVar(
                            vtype=GRB.BINARY, 
                            name=f"x_{client}_{period}_{v}_{pos}"
                        )
            
            # Contrainte: Chaque client doit être inséré exactement une fois dans sa période
            for client, period in removed_clients:
                model.addConstr(
                    quicksum(insertion_vars[(client, period, v, pos)]
                            for v in range(V)
                            for pos in range(1, len(destroyed_solution[period][v]["route"])))
                    == 1,
                    name=f"insert_{client}_{period}"
                )
            
            # Contrainte de capacité (simplifiée)
            for period in range(T):
                for v in range(V):
                    current_load = sum(q for q, _ in destroyed_solution[period][v]["quantities"])
                    model.addConstr(
                        current_load + quicksum(Demand[client, period] * insertion_vars[(client, period, v, pos)]
                                for (client, t) in removed_clients if t == period
                                for pos in range(1, len(destroyed_solution[period][v]["route"]))
                                if (client, period, v, pos) in insertion_vars)
                        <= Q,
                        name=f"capacity_{period}_{v}"
                    )
            
            # Objectif: Minimiser le coût d'insertion
            insertion_cost = 0
            for (client, period, v, pos), var in insertion_vars.items():
                route = destroyed_solution[period][v]["route"]
                if pos < len(route):
                    # Coût d'insertion = distance ajoutée
                    prev_node = route[pos - 1]
                    next_node = route[pos]
                    added_distance = (Distance[prev_node, client] + 
                                    Distance[client, next_node] - 
                                    Distance[prev_node, next_node])
                    insertion_cost += added_distance * var
            
            model.setObjective(insertion_cost, GRB.MINIMIZE)
            
            # Résoudre
            model.optimize()
            
            if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
                # Reconstruire la solution
                repaired_solution = copy.deepcopy(destroyed_solution)
                
                # Trier les insertions par position pour éviter les décalages
                insertions = []
                for (client, period, v, pos), var in insertion_vars.items():
                    if var.X > 0.5:  # Client inséré
                        insertions.append((period, v, pos, client))
                
                # Grouper par (period, v) et trier par position décroissante
                from collections import defaultdict
                insertions_by_route = defaultdict(list)
                for period, v, pos, client in insertions:
                    insertions_by_route[(period, v)].append((pos, client))
                
                # Insérer en ordre décroissant de position pour éviter décalages
                for (period, v), pos_clients in insertions_by_route.items():
                    pos_clients.sort(reverse=True)
                    for pos, client in pos_clients:
                        route = repaired_solution[period][v]["route"]
                        route.insert(pos, client)
                        
                        # Calculer les quantités
                        delivery = min(Demand[client, period], Q)
                        pickup = 0
                        repaired_solution[period][v]["quantities"].insert(
                            pos - 1, 
                            (delivery, pickup)
                        )
                
                return repaired_solution
            else:
                return None
                
        except Exception as e:
            print(f"  ⚠️ Erreur Gurobi lors de la réparation: {e}")
            return None
    
    def improve_solution(self, individual):
        """
        Améliore une solution avec LNS + MIP.
        
        Args:
            individual: Solution NSGA-II à améliorer
            
        Returns:
            best_solution: Meilleure solution trouvée
            improved: True si amélioration
        """
        best_solution = copy.deepcopy(individual)
        best_fitness = toolbox.evaluate(best_solution)
        improved = False
        
        print(f"\n  🔧 LNS-MIP: Fitness initiale = Coût:{best_fitness[0]:.2f}, Social:{best_fitness[1]:.2f}")
        
        for iteration in range(self.max_iterations):
            # Phase DESTROY
            destroyed, removed = self.destroy(best_solution, seed=iteration)
            
            if not removed:
                print(f"  ⚠️ Itération {iteration+1}: Aucun client à retirer")
                continue
            
            print(f"  🗑️  Itération {iteration+1}: {len(removed)} clients retirés")
            
            # Phase REPAIR avec Gurobi
            repaired = self.repair_with_gurobi(destroyed, removed)
            
            if repaired is not None:
                # Évaluer la nouvelle solution
                new_fitness = toolbox.evaluate(repaired)
                
                # Accepter si amélioration (au moins un objectif)
                if (new_fitness[0] < best_fitness[0] or new_fitness[1] < best_fitness[1]):
                    best_solution = repaired
                    best_fitness = new_fitness
                    improved = True
                    print(f"  ✓ Amélioration → Coût:{new_fitness[0]:.2f}, Social:{new_fitness[1]:.2f}")
                else:
                    print(f"  → Pas d'amélioration (Coût:{new_fitness[0]:.2f}, Social:{new_fitness[1]:.2f})")
            else:
                print(f"  ✗ Échec réparation")
        
        if improved:
            print(f"  ✅ Solution finale: Coût:{best_fitness[0]:.2f}, Social:{best_fitness[1]:.2f}")
        else:
            print(f"  ⚠️ Aucune amélioration trouvée")
        
        return best_solution, improved


def apply_matheuristic_to_pareto(pareto_front, num_solutions=3):
    """
    Applique la matheuristique LNS-MIP aux meilleures solutions du front de Pareto.
    
    Args:
        pareto_front: Front de Pareto de NSGA-II
        num_solutions: Nombre de solutions à améliorer
        
    Returns:
        improved_pareto: Nouveau front de Pareto avec solutions améliorées
    """
    if not GUROBI_AVAILABLE:
        print("\n⚠️ Gurobi non disponible. Matheuristique désactivée.")
        return pareto_front
    
    print("\n" + "="*100)
    print("=== APPLICATION DE LA MATHEURISTIQUE LNS-MIP ===")
    print("="*100)
    
    # Initialiser la matheuristique
    lns_mip = LNS_MIP_Matheuristic(
        destruction_rate=0.3,  # 30% des clients retirés
        time_limit=30,         # 30 secondes par réparation
        max_iterations=5       # 5 itérations LNS
    )
    
    # Sélectionner les meilleures solutions (diversifiées)
    sorted_pareto = sorted(pareto_front, key=lambda ind: (ind.fitness.values[0], ind.fitness.values[1]))
    num_solutions = min(num_solutions, len(sorted_pareto))
    selected_solutions = sorted_pareto[:num_solutions]
    
    print(f"\n📊 {num_solutions} solutions sélectionnées pour amélioration")
    
    # Améliorer chaque solution
    improved_solutions = []
    for i, solution in enumerate(selected_solutions, 1):
        print(f"\n{'='*80}")
        print(f"Solution {i}/{num_solutions}")
        print(f"{'='*80}")
        print(f"  Fitness avant: Coût={solution.fitness.values[0]:.2f}, Social={solution.fitness.values[1]:.2f}")
        
        improved, was_improved = lns_mip.improve_solution(solution)
        
        if was_improved:
            improved.fitness.values = toolbox.evaluate(improved)
            improved_solutions.append(improved)
            print(f"  Fitness après: Coût={improved.fitness.values[0]:.2f}, Social={improved.fitness.values[1]:.2f}")
        else:
            improved_solutions.append(solution)
    
    # Reconstruire le front de Pareto avec les solutions améliorées
    combined = list(pareto_front) + improved_solutions
    improved_pareto = tools.ParetoFront()
    improved_pareto.update(combined)
    
    print(f"\n{'='*100}")
    print(f"✅ Matheuristique terminée!")
    print(f"   Front de Pareto original: {len(pareto_front)} solutions")
    print(f"   Front de Pareto amélioré: {len(improved_pareto)} solutions")
    print(f"{'='*100}")
    
    return improved_pareto


# ============================================================================================================
# MATHEURISTIQUE PAR DÉCOMPOSITION TEMPORELLE (Archetti & Speranza, 2014)
# ============================================================================================================

class TemporalDecomposition_Matheuristic:
    """
    Matheuristique basée sur la décomposition temporelle + MIP
    Inspirée de Archetti & Speranza (2014) - Section "Decomposition approaches"
    
    Principe:
    1. NSGA-II génère une solution initiale
    2. Pour chaque période t:
       a) Fixer les niveaux de stock des périodes précédentes
       b) Gurobi optimise les routes de la période t
       c) Propager les stocks à la période suivante
    3. Combiner toutes les périodes optimisées
    """
    
    def __init__(self, time_limit_per_period=60):
        """
        Args:
            time_limit_per_period: Limite de temps Gurobi par période (secondes)
        """
        self.time_limit_per_period = time_limit_per_period
    
    def optimize_period_with_gurobi(self, period_solution, period_index, stock_levels):
        """
        Optimise les routes d'une période donnée avec Gurobi.
        
        Args:
            period_solution: Solution NSGA-II pour cette période
            period_index: Indice de la période (0 à T-1)
            stock_levels: Niveaux de stock actuels {"full": [...], "empty": [...]}
            
        Returns:
            optimized_period: Période optimisée
            new_stock_levels: Nouveaux niveaux de stock après cette période
        """
        if not GUROBI_AVAILABLE:
            return period_solution, stock_levels
        
        try:
            # Créer le modèle Gurobi pour cette période
            model = Model(f"Period_{period_index}_Optimization")
            model.setParam('OutputFlag', 0)
            model.setParam('TimeLimit', self.time_limit_per_period)
            model.setParam('MIPGap', 0.05)
            
            # Extraire les clients à servir dans cette période
            clients_in_period = set()
            for vehicle in period_solution:
                clients_in_period.update(set(vehicle["route"]) - {0})
            clients_list = list(clients_in_period)
            
            if not clients_list:
                return period_solution, stock_levels
            
            # Variables: y[i,j,v] = 1 si véhicule v utilise l'arc (i,j)
            arcs = [(i, j) for i in range(N) for j in range(N) if i != j]
            y = {}
            for i, j in arcs:
                for v in range(V):
                    y[i, j, v] = model.addVar(vtype=GRB.BINARY, name=f"y_{i}_{j}_{v}")
            
            # Variables: q[i,v] = quantité livrée au client i par véhicule v
            q = {}
            for i in clients_list:
                for v in range(V):
                    q[i, v] = model.addVar(vtype=GRB.CONTINUOUS, lb=0, ub=Q, name=f"q_{i}_{v}")
            
            # Contrainte: Chaque client doit être visité exactement une fois
            for i in clients_list:
                model.addConstr(
                    quicksum(y[j, i, v] for j in range(N) if j != i for v in range(V)) == 1,
                    name=f"visit_{i}"
                )
            
            # Contrainte: Conservation du flot (entrée = sortie)
            for i in clients_list:
                for v in range(V):
                    model.addConstr(
                        quicksum(y[i, j, v] for j in range(N) if j != i) == 
                        quicksum(y[j, i, v] for j in range(N) if j != i),
                        name=f"flow_{i}_{v}"
                    )
            
            # Contrainte: Capacité du véhicule
            for v in range(V):
                model.addConstr(
                    quicksum(q[i, v] for i in clients_list) <= Q,
                    name=f"capacity_{v}"
                )
            
            # Contrainte: Chaque véhicule part et revient au dépôt
            for v in range(V):
                model.addConstr(
                    quicksum(y[0, j, v] for j in clients_list) <= 1,
                    name=f"depot_out_{v}"
                )
                model.addConstr(
                    quicksum(y[i, 0, v] for i in clients_list) <= 1,
                    name=f"depot_in_{v}"
                )
            
            # Objectif: Minimiser la distance totale
            total_distance = quicksum(
                Distance[i, j] * y[i, j, v]
                for i, j in arcs
                for v in range(V)
                if (i, j, v) in y
            )
            
            model.setObjective(total_distance, GRB.MINIMIZE)
            
            # Résoudre
            model.optimize()
            
            if model.status == GRB.OPTIMAL or model.status == GRB.TIME_LIMIT:
                # Reconstruire la solution à partir des variables Gurobi
                optimized_period = []
                
                for v in range(V):
                    # Extraire la route du véhicule v
                    route = [0]  # Commence au dépôt
                    current = 0
                    visited = set([0])
                    quantities = []
                    
                    # Suivre les arcs activés
                    while len(visited) < len(clients_list) + 1:
                        next_node = None
                        for j in range(N):
                            if j not in visited and (current, j, v) in y:
                                if y[current, j, v].X > 0.5:
                                    next_node = j
                                    break
                        
                        if next_node is None or next_node == 0:
                            break
                        
                        route.append(next_node)
                        visited.add(next_node)
                        
                        # Quantité livrée
                        if next_node in clients_list:
                            delivery = q[next_node, v].X if (next_node, v) in q else 0
                            quantities.append((delivery, 0))
                        
                        current = next_node
                    
                    route.append(0)  # Retour au dépôt
                    
                    if len(route) > 2:  # Si le véhicule a visité au moins un client
                        optimized_period.append({
                            "route": route,
                            "quantities": quantities
                        })
                
                # Si aucune route générée, garder l'originale
                if not optimized_period:
                    optimized_period = period_solution
                
                # Mettre à jour les niveaux de stock (simplifiée)
                new_stock_levels = copy.deepcopy(stock_levels)
                for i in clients_list:
                    total_delivered = sum(q[i, v].X for v in range(V) if (i, v) in q)
                    new_stock_levels["full"][i] += total_delivered - Demand[i, period_index]
                    new_stock_levels["full"][i] = min(max(new_stock_levels["full"][i], 0), CL[i])
                
                return optimized_period, new_stock_levels
            else:
                return period_solution, stock_levels
                
        except Exception as e:
            print(f"  ⚠️ Erreur Gurobi période {period_index}: {e}")
            return period_solution, stock_levels
    
    def improve_solution(self, individual):
        """
        Améliore une solution avec décomposition temporelle + MIP.
        
        Args:
            individual: Solution NSGA-II à améliorer
            
        Returns:
            improved_solution: Solution améliorée
            improved: True si amélioration
        """
        improved_solution = copy.deepcopy(individual)
        initial_fitness = toolbox.evaluate(individual)
        
        print(f"\n  🔧 Décomposition temporelle: Fitness initiale = Coût:{initial_fitness[0]:.2f}, Social:{initial_fitness[1]:.2f}")
        
        # Initialiser les niveaux de stock
        stock_levels = {"full": I0L[:], "empty": I0E[:]}
        
        # Optimiser période par période
        for t in range(T):
            print(f"  📅 Optimisation période {t+1}/{T}...")
            
            period_solution = improved_solution[t]
            optimized_period, stock_levels = self.optimize_period_with_gurobi(
                period_solution, t, stock_levels
            )
            improved_solution[t] = optimized_period
        
        # Évaluer la solution améliorée
        final_fitness = toolbox.evaluate(improved_solution)
        improved = (final_fitness[0] < initial_fitness[0] or final_fitness[1] < initial_fitness[1])
        
        if improved:
            print(f"  ✅ Solution améliorée: Coût:{final_fitness[0]:.2f}, Social:{final_fitness[1]:.2f}")
        else:
            print(f"  ⚠️ Pas d'amélioration: Coût:{final_fitness[0]:.2f}, Social:{final_fitness[1]:.2f}")
        
        return improved_solution, improved


def apply_temporal_decomposition_to_pareto(pareto_front, num_solutions=3):
    """
    Applique la matheuristique par décomposition temporelle aux meilleures solutions du front de Pareto.
    
    Args:
        pareto_front: Front de Pareto de NSGA-II
        num_solutions: Nombre de solutions à améliorer
        
    Returns:
        improved_pareto: Nouveau front de Pareto avec solutions améliorées
    """
    if not GUROBI_AVAILABLE:
        print("\n⚠️ Gurobi non disponible. Matheuristique désactivée.")
        return pareto_front
    
    print("\n" + "="*100)
    print("=== APPLICATION DE LA MATHEURISTIQUE PAR DÉCOMPOSITION TEMPORELLE ===")
    print("="*100)
    
    # Initialiser la matheuristique
    temporal_decomp = TemporalDecomposition_Matheuristic(
        time_limit_per_period=30  # 30 secondes par période
    )
    
    # Sélectionner les meilleures solutions
    sorted_pareto = sorted(pareto_front, key=lambda ind: (ind.fitness.values[0], ind.fitness.values[1]))
    num_solutions = min(num_solutions, len(sorted_pareto))
    selected_solutions = sorted_pareto[:num_solutions]
    
    print(f"\n📊 {num_solutions} solutions sélectionnées pour amélioration")
    
    # Améliorer chaque solution
    improved_solutions = []
    for i, solution in enumerate(selected_solutions, 1):
        print(f"\n{'='*80}")
        print(f"Solution {i}/{num_solutions}")
        print(f"{'='*80}")
        print(f"  Fitness avant: Coût={solution.fitness.values[0]:.2f}, Social={solution.fitness.values[1]:.2f}")
        
        improved, was_improved = temporal_decomp.improve_solution(solution)
        
        if was_improved:
            improved.fitness.values = toolbox.evaluate(improved)
            improved_solutions.append(improved)
            print(f"  Fitness après: Coût={improved.fitness.values[0]:.2f}, Social={improved.fitness.values[1]:.2f}")
        else:
            improved_solutions.append(solution)
    
    # Reconstruire le front de Pareto avec les solutions améliorées
    combined = list(pareto_front) + improved_solutions
    improved_pareto = tools.ParetoFront()
    improved_pareto.update(combined)
    
    print(f"\n{'='*100}")
    print(f"✅ Matheuristique par décomposition terminée!")
    print(f"   Front de Pareto original: {len(pareto_front)} solutions")
    print(f"   Front de Pareto amélioré: {len(improved_pareto)} solutions")
    print(f"{'='*100}")
    
    return improved_pareto


def main():
    """
    Fonction principale pour exécuter NSGA-II + Matheuristique LNS-MIP.
    Utilise l'instance chargée globalement par load_instance().
    Le nombre de runs est défini dans COMMON_PARAMS["NUM_RUNS"].
    """
    num_runs = COMMON_PARAMS["NUM_RUNS"]
    
    print("="*100)
    print("=== EXÉCUTION DE LA MÉTAHEURISTIQUE : NSGA-II ===")
    print(f"=== Nombre de runs: {num_runs} ===")
    print("="*100)
    
    # Récupérer la solution Gurobi de l'instance courante
    # Note: On doit trouver l'instance courante dans INSTANCES
    solution_gurobi = None
    for inst_name, inst_data in INSTANCES.items():
        # Comparer les paramètres pour identifier l'instance courante
        if (inst_data["N"] == N and 
            inst_data["Q"] == Q and 
            inst_data["T"] == T and 
            inst_data["V"] == V and
            inst_data["CL"] == CL):
            solution_gurobi = inst_data['solution_gurobi']
            print(f"\n📊 Instance courante identifiée: {inst_name}")
            print(f"   Solution Gurobi de référence: {solution_gurobi}")
            break
    
    if solution_gurobi is None:
        print("\n⚠️  Attention: Solution Gurobi non trouvée pour l'instance courante!")
        solution_gurobi = (0, 0)  # Valeur par défaut
    
    # ========== PHASE 1: NSGA-II ==========
    print("\n" + "="*100)
    print("=== PHASE 1 : NSGA-II (Métaheuristique) ===")
    print("="*100)
    
    # Exécuter plusieurs simulations NSGA-II
    all_populations_nsga2, _ = multiple_runs_nsga2(num_runs)

    # Construire le front de Pareto global NSGA-II
    pareto_global_nsga2 = construire_front_pareto_global(all_populations_nsga2)
    print(f"\nFront de Pareto global NSGA-II contient {len(pareto_global_nsga2)} solutions.")

    # Trouver la meilleure solution NSGA-II selon l'approche lexicographique
    meilleure_solution_nsga2, valeurs_meilleure_solution_nsga2 = trouver_meilleure_solution_pareto(pareto_global_nsga2)

    # Afficher les résultats NSGA-II
    print("\n=== Meilleure solution NSGA-II (approche lexicographique: coût → social) ===")
    print(f"  - Coût total : {valeurs_meilleure_solution_nsga2[0]:.2f}")
    print(f"  - Impact social : {valeurs_meilleure_solution_nsga2[1]:.2f}")
    
    # Afficher la décomposition du coût pour NSGA-II
    nsga2_breakdown = calculate_cost_breakdown(meilleure_solution_nsga2)
    afficher_decomposition_cout(nsga2_breakdown, "NSGA-II", CURRENT_INSTANCE_NAME)
    
    # Comparaison avec Gurobi si disponible
    if solution_gurobi and solution_gurobi != (0, 0):
        gap_nsga2_cost, gap_nsga2_social = calculer_gap_multi_objectifs(valeurs_meilleure_solution_nsga2, solution_gurobi)
        print(f"\n📊 Comparaison avec Gurobi:")
        print(f"  - Gurobi Coût : {solution_gurobi[0]:.2f}")
        print(f"  - Gurobi Social : {solution_gurobi[1]:.2f}")
        print(f"  - Gap Coût : {gap_nsga2_cost:+.2f}%")
        print(f"  - Gap Social : {gap_nsga2_social:+.2f}%")

    # AFFICHER LES TABLEAUX RÉCAPITULATIFS DES FRONTS DE PARETO
    print("\n" + "="*100)
    print("=== FRONT DE PARETO GLOBAL NSGA-II ===")
    print("="*100)
    afficher_tableau_pareto_global(pareto_global_nsga2)

    # Visualiser les fronts de Pareto NSGA-II seul
    all_individuals_nsga2 = [ind for pop in all_populations_nsga2 for ind in pop]
    visualiser_pareto_separe(all_individuals_nsga2, pareto_global_nsga2, "NSGA-II", CURRENT_INSTANCE_NAME)

    # ========== PHASE 2: MATHEURISTIQUE LNS-MIP ==========
    print("\n" + "="*100)
    print("=== PHASE 2 : MATHEURISTIQUE LNS-MIP (Archetti & Speranza, 2014 - Improvement) ===")
    print("="*100)
    
    # Appliquer la matheuristique LNS-MIP aux meilleures solutions
    pareto_lns = apply_matheuristic_to_pareto(
        pareto_global_nsga2, 
        num_solutions=min(3, len(pareto_global_nsga2))
    )
    
    # Trouver la meilleure solution après LNS-MIP
    meilleure_solution_lns, valeurs_meilleure_lns = trouver_meilleure_solution_pareto(pareto_lns)
    
    # Afficher la décomposition du coût pour LNS-MIP
    lns_breakdown = calculate_cost_breakdown(meilleure_solution_lns)
    afficher_decomposition_cout(lns_breakdown, "NSGA-II + LNS-MIP", CURRENT_INSTANCE_NAME)

    # ========== PHASE 3: MATHEURISTIQUE PAR DÉCOMPOSITION TEMPORELLE ==========
    print("\n" + "="*100)
    print("=== PHASE 3 : MATHEURISTIQUE PAR DÉCOMPOSITION TEMPORELLE (Archetti & Speranza, 2014 - Decomposition) ===")
    print("="*100)
    
    # Appliquer la décomposition temporelle aux meilleures solutions
    pareto_decomp = apply_temporal_decomposition_to_pareto(
        pareto_global_nsga2, 
        num_solutions=min(3, len(pareto_global_nsga2))
    )
    
    # Trouver la meilleure solution après décomposition
    meilleure_solution_decomp, valeurs_meilleure_decomp = trouver_meilleure_solution_pareto(pareto_decomp)
    
    # Afficher la décomposition du coût pour la décomposition temporelle
    decomp_breakdown = calculate_cost_breakdown(meilleure_solution_decomp)
    afficher_decomposition_cout(decomp_breakdown, "NSGA-II + Décomposition", CURRENT_INSTANCE_NAME)

    # AFFICHER LES TABLEAUX DES FRONTS DE PARETO
    print("\n" + "="*100)
    print("=== FRONT DE PARETO - NSGA-II + LNS-MIP ===")
    print("="*80)
    afficher_tableau_pareto_global(pareto_lns)

    print("\n" + "="*100)
    print("=== FRONT DE PARETO - NSGA-II + DÉCOMPOSITION ===")
    print("="*100)
    afficher_tableau_pareto_global(pareto_decomp)
    
    # Visualiser les fronts de Pareto
    
    visualiser_pareto_separe(all_individuals_nsga2, pareto_lns, "NSGA-II+LNS-MIP", CURRENT_INSTANCE_NAME)
    
    visualiser_pareto_separe(all_individuals_nsga2, pareto_decomp, "NSGA-II+Décomposition", CURRENT_INSTANCE_NAME)

    # Calculer les gaps par rapport à Gurobi pour toutes les approches
    if solution_gurobi and solution_gurobi != (0, 0):
        gap_nsga2_cost, gap_nsga2_social = calculer_gap_multi_objectifs(valeurs_meilleure_solution_nsga2, solution_gurobi)
        gap_lns_cost, gap_lns_social = calculer_gap_multi_objectifs(valeurs_meilleure_lns, solution_gurobi)
        gap_decomp_cost, gap_decomp_social = calculer_gap_multi_objectifs(valeurs_meilleure_decomp, solution_gurobi)
        
        print("\n" + "="*100)
        print("=== TABLEAU RÉCAPITULATIF: COMPARAISON DES 3 APPROCHES VS GUROBI ===")
        print("="*100)
        print(f"\n🎯 Solution de référence Gurobi:")
        print(f"    - Coût total : {solution_gurobi[0]:.2f}")
        print(f"    - Impact social : {solution_gurobi[1]:.2f}")
        
        print(f"\n{'Approche':<30} {'Coût':<15} {'Social':<15} {'Gap Coût (%)':<15} {'Gap Social (%)':<15}")
        print("="*100)
        print(f"{'NSGA-II':<30} {valeurs_meilleure_solution_nsga2[0]:<15.2f} {valeurs_meilleure_solution_nsga2[1]:<15.2f} {gap_nsga2_cost:<15.2f} {gap_nsga2_social:<15.2f}")
        print(f"{'NSGA-II + LNS-MIP':<30} {valeurs_meilleure_lns[0]:<15.2f} {valeurs_meilleure_lns[1]:<15.2f} {gap_lns_cost:<15.2f} {gap_lns_social:<15.2f}")
        print(f"{'NSGA-II + Décomposition':<30} {valeurs_meilleure_decomp[0]:<15.2f} {valeurs_meilleure_decomp[1]:<15.2f} {gap_decomp_cost:<15.2f} {gap_decomp_social:<15.2f}")
        print("="*100)
    else:
        gap_nsga2_cost = gap_nsga2_social = None
        gap_lns_cost = gap_lns_social = None
        gap_decomp_cost = gap_decomp_social = None
    
    # Retourner les résultats pour l'analyse statistique globale
    return {
        'instance_name': CURRENT_INSTANCE_NAME,
        'gurobi': solution_gurobi,
        'nsga2': {
            'populations': all_populations_nsga2,
            'pareto': pareto_global_nsga2,
            'best_solution': meilleure_solution_nsga2,
            'best_values': valeurs_meilleure_solution_nsga2,
            'gap_cost': gap_nsga2_cost,
            'gap_social': gap_nsga2_social
        },
        'nsga2_lns_mip': {
            'pareto': pareto_lns,
            'best_solution': meilleure_solution_lns,
            'best_values': valeurs_meilleure_lns,
            'gap_cost': gap_lns_cost,
            'gap_social': gap_lns_social
        },
        'nsga2_decomposition': {
            'pareto': pareto_decomp,
            'best_solution': meilleure_solution_decomp,
            'best_values': valeurs_meilleure_decomp,
            'gap_cost': gap_decomp_cost,
            'gap_social': gap_decomp_social
        }
    }

def visualizer_routes_graphiques(results_dict, instances_dict):
    """
    Crée une visualisation graphique des routes similaire à MOEA/D.
    Affiche les routes avec dépôt au centre, clients autour, périodes en 2x2.
    """
    global ALL_FIGURES
    
    print("\n" + "="*120)
    print("📊 GÉNÉRATION DES VISUALISATIONS GRAPHIQUES DES ROUTES")
    print("="*120)
    
    for instance_name, results in results_dict.items():
        if instance_name not in instances_dict:
            continue
        
        instance_data = instances_dict[instance_name]
        N = instance_data['N']
        T = instance_data['T']
        
        approaches = [
            ('NSGA-II', results['nsga2']['best_solution']),
            ('NSGA-II + LNS-MIP', results['nsga2_lns_mip']['best_solution']),
            ('NSGA-II + Décomposition', results['nsga2_decomposition']['best_solution'])
        ]
        
        for approach_name, solution in approaches:
            try:
                # Créer figure avec 2x2 pour 4 périodes
                fig, axes = plt.subplots(2, 2, figsize=(16, 14))
                axes = axes.flatten()
                
                # Couleurs pour différents véhicules
                colors = ['#0066CC', '#00AA00', '#FF6600', '#CC0000', '#9933FF', '#FF0066', '#00CCCC']
                
                for period_idx in range(min(T, 4)):
                    ax = axes[period_idx]
                    
                    # Positionner les clients en cercle
                    positions = {}
                    positions[0] = (0, 0)  # Dépôt au centre
                    
                    # Clients autour du dépôt
                    for i in range(1, N):
                        angle = 2 * np.pi * (i - 1) / (N - 1)
                        x = 5 * np.cos(angle)
                        y = 5 * np.sin(angle)
                        positions[i] = (x, y)
                    
                    # Tracer les routes
                    if isinstance(solution, list) and period_idx < len(solution):
                        period_routes = solution[period_idx]
                        
                        if isinstance(period_routes, list):
                            for vehicle_idx, route_data in enumerate(period_routes):
                                if isinstance(route_data, dict):
                                    route = route_data.get('route', [])
                                else:
                                    route = route_data
                                
                                if isinstance(route, (list, tuple)) and len(route) > 1:
                                    color = colors[vehicle_idx % len(colors)]
                                    
                                    # Tracer les segments de la route
                                    for i in range(len(route) - 1):
                                        x_coords = [positions[route[i]][0], positions[route[i+1]][0]]
                                        y_coords = [positions[route[i]][1], positions[route[i+1]][1]]
                                        ax.plot(x_coords, y_coords, color=color, linewidth=2.5, alpha=0.7)
                    
                    # Afficher les nœuds
                    # Dépôt
                    ax.plot(0, 0, 'ro', markersize=20, label='Dépôt', zorder=5)
                    ax.text(0, 0, '0', ha='center', va='center', fontsize=10, fontweight='bold', color='white')
                    
                    # Clients
                    for i in range(1, N):
                        x, y = positions[i]
                        ax.plot(x, y, 'o', color='lightblue', markersize=18, edgecolors='navy', linewidths=2, zorder=4)
                        ax.text(x, y, str(i), ha='center', va='center', fontsize=11, fontweight='bold')
                    
                    # Légende des véhicules
                    if isinstance(solution, list) and period_idx < len(solution):
                        period_routes = solution[period_idx]
                        if isinstance(period_routes, list):
                            for vehicle_idx in range(len(period_routes)):
                                color = colors[vehicle_idx % len(colors)]
                                ax.plot([], [], color=color, linewidth=2.5, label=f'Véhicule {vehicle_idx + 1}')
                    
                    ax.legend(loc='upper right', fontsize=9)
                    ax.set_xlim(-7, 7)
                    ax.set_ylim(-7, 7)
                    ax.set_aspect('equal')
                    ax.set_title(f'Période {period_idx + 1} - {approach_name}', fontsize=12, fontweight='bold')
                    ax.grid(True, alpha=0.2)
                    ax.set_xlabel('X')
                    ax.set_ylabel('Y')
                
                fig.suptitle(f'{instance_name.upper()} - {approach_name}\nVisualisation des Routes par Période', 
                            fontsize=16, fontweight='bold', y=0.995)
                
                plt.tight_layout(rect=[0, 0, 1, 0.99])
                ALL_FIGURES.append((fig, f"{instance_name} - {approach_name} - Routes Graphiques"))
                print(f"   ✅ Visualisation graphique créée: {approach_name} - {instance_name}")
                
            except Exception as e:
                print(f"   ⚠️ Erreur pour {approach_name} - {instance_name}: {str(e)}")




def afficher_routes_comparaison(results_dict, instances_dict):
    """
    Affiche les routes choisies par chaque méthode dans la comparaison.
    Inclut : temps de conduite (minutes), nombre de pauses, durée de pause, nombre de chauffeurs.
    """
    global ALL_FIGURES
    
    # Paramètres (à adapter selon vos données)
    MAX_DRIVING_TIME = 180  # minutes (3 heures de conduite continue max)
    BREAK_DURATION = 30     # minutes (durée d'une pause)
    DRIVING_SPEED = 50      # km/h
    
    print("\n" + "="*120)
    print("🛣️  AFFICHAGE DES ROUTES CHOISIES PAR CHAQUE MÉTHODE")
    print("="*120)
    
    for instance_name, results in results_dict.items():
        if instance_name not in instances_dict:
            continue
        
        instance_data = instances_dict[instance_name]
        N = instance_data['N']
        T = instance_data['T']
        Distance = instance_data['Distance']
        
        approaches = [
            ('NSGA-II', results['nsga2']['best_solution']),
            ('NSGA-II + LNS-MIP', results['nsga2_lns_mip']['best_solution']),
            ('NSGA-II + Décomposition', results['nsga2_decomposition']['best_solution'])
        ]
        
        for approach_name, solution in approaches:
            try:
                print(f"\n📍 {approach_name} - {instance_name}")
                
                if isinstance(solution, list):
                    for period_idx, period_routes in enumerate(solution):
                        print(f"\n  Période {period_idx + 1}:")
                        
                        total_drivers = 0
                        total_hours = 0.0
                        total_driving_minutes = 0
                        total_breaks = 0
                        total_break_duration = 0
                        
                        if isinstance(period_routes, list):
                            for route_idx, route_data in enumerate(period_routes):
                                if isinstance(route_data, dict):
                                    route = route_data.get('route', [])
                                    social_option = route_data.get('social_option', None)
                                else:
                                    route = route_data
                                    social_option = None
                                
                                if isinstance(route, (list, tuple)) and len(route) > 2:  # Route active avec clients
                                    # Calculer la distance et le temps de conduite
                                    route_distance = 0.0
                                    for i in range(len(route) - 1):
                                        route_distance += Distance[route[i], route[i + 1]]
                                    
                                    # Temps de conduite en minutes et heures
                                    driving_minutes = (route_distance / DRIVING_SPEED) * 60
                                    route_hours = route_distance / DRIVING_SPEED
                                    
                                    # Calculer le nombre de pauses
                                    num_breaks = 0
                                    if social_option == "breaks" or (social_option is None and driving_minutes > MAX_DRIVING_TIME):
                                        # Calcul des pauses selon la logique
                                        accumulated_time = 0
                                        for i in range(len(route) - 2):  # Pas de pause après le dernier client
                                            node_from = route[i]
                                            node_to = route[i + 1]
                                            segment_distance = Distance[node_from, node_to]
                                            segment_time = (segment_distance / DRIVING_SPEED) * 60
                                            accumulated_time += segment_time
                                            
                                            # Pause nécessaire
                                            if accumulated_time >= MAX_DRIVING_TIME:
                                                num_breaks += 1
                                                accumulated_time = 0
                                    
                                    # Nombre de chauffeurs
                                    num_drivers = 2 if social_option == "additional_driver" else 1
                                    
                                    # Durée totale de pause
                                    total_pause_duration = num_breaks * BREAK_DURATION
                                    
                                    route_str = " → ".join(str(c) for c in route)
                                    print(f"    Véhicule {route_idx + 1}: {route_str}")
                                    print(f"                  Distance: {route_distance:.2f} km")
                                    print(f"                  ⏱️  Temps de conduite: {driving_minutes:.0f} min | {route_hours:.2f}h")
                                    print(f"                  🚗 Chauffeurs: {num_drivers}")
                                    print(f"                  ⏸️  Pauses: {num_breaks} × {BREAK_DURATION} min = {total_pause_duration} min")
                                    
                                    total_drivers += num_drivers
                                    total_hours += route_hours
                                    total_driving_minutes += driving_minutes
                                    total_breaks += num_breaks
                                    total_break_duration += total_pause_duration
                            
                            # Afficher les totaux de la période
                            if total_drivers > 0:
                                total_break_hours = total_break_duration / 60
                                print(f"\n    ▬ Résumé Période {period_idx + 1}:")
                                print(f"      • Chauffeurs: {total_drivers}")
                                print(f"      • Temps de conduite: {total_driving_minutes:.0f} min ({total_hours:.2f}h)")
                                print(f"      • Pauses: {total_breaks} pauses × {BREAK_DURATION} min = {total_break_duration} min ({total_break_hours:.2f}h)")
                
            except Exception as e:
                print(f"  ⚠️ Erreur lors de l'affichage: {str(e)}")


def visualiser_routes_avec_onglets(results_dict, instances_dict):
    """
    Crée une visualisation interactive avec des onglets (tabs) pour chaque méthode.
    Chaque onglet affiche les 4 périodes avec:
    - Nœuds numérotés (dépôt = 0, clients = 1 à N-1)
    - Nombre de chauffeurs par route
    - Nombre d'heures travaillées
    - Routes tracées avec couleurs différentes
    """
    global ALL_FIGURES
    
    print("\n" + "="*120)
    print("📊 GÉNÉRATION DES VISUALISATIONS INTERACTIVES PAR MÉTHODE (avec Onglets)")
    print("="*120)
    
    for instance_name, results in results_dict.items():
        if instance_name not in instances_dict:
            continue
        
        instance_data = instances_dict[instance_name]
        N = instance_data['N']
        T = instance_data['T']
        Distance = instance_data['Distance']
        
        approaches = [
            ('NSGA-II', results['nsga2']['best_solution']),
            ('NSGA-II + LNS-MIP', results['nsga2_lns_mip']['best_solution']),
            ('NSGA-II + Décomposition', results['nsga2_decomposition']['best_solution'])
        ]
        
        for approach_name, solution in approaches:
            try:
                # Créer une figure avec 4 sous-figures (une par période)
                fig, axes = plt.subplots(2, 2, figsize=(18, 16))
                axes = axes.flatten()
                
                # Couleurs pour différents véhicules
                colors = ['#0066CC', '#00AA00', '#FF6600', '#CC0000', '#9933FF', '#FF0066', '#00CCCC', '#9900CC']
                
                total_drivers = 0
                total_working_hours = 0
                
                for period_idx in range(min(T, 4)):
                    ax = axes[period_idx]
                    
                    # Positionner les nœuds (dépôt au centre, clients autour)
                    positions = {}
                    positions[0] = (0, 0)  # Dépôt au centre
                    
                    # Clients en cercle autour du dépôt
                    for i in range(1, N):
                        angle = 2 * np.pi * (i - 1) / (N - 1)
                        x = 5 * np.cos(angle)
                        y = 5 * np.sin(angle)
                        positions[i] = (x, y)
                    
                    # Extraire et tracer les routes de la période
                    period_drivers = 0
                    period_working_hours = 0
                    
                    if isinstance(solution, list) and period_idx < len(solution):
                        period_routes = solution[period_idx]
                        
                        if isinstance(period_routes, list):
                            for vehicle_idx, route_data in enumerate(period_routes):
                                # Extraire la route (compatible avec dict et list)
                                if isinstance(route_data, dict):
                                    route = route_data.get('route', [])
                                    quantities = route_data.get('quantities', [])
                                else:
                                    route = route_data if isinstance(route_data, (list, tuple)) else []
                                    quantities = []
                                
                                if isinstance(route, (list, tuple)) and len(route) > 1:
                                    color = colors[vehicle_idx % len(colors)]
                                    
                                    # Calculer le temps de conduite pour cette route
                                    driving_time = 0
                                    for i in range(len(route) - 1):
                                        if 0 <= route[i] < len(Distance) and 0 <= route[i+1] < len(Distance):
                                            distance = Distance[route[i]][route[i+1]]
                                            driving_time += distance / 60  # Convertir km en heures (60 km/h)
                                    
                                    # Tracer les segments de la route
                                    for i in range(len(route) - 1):
                                        x_coords = [positions[route[i]][0], positions[route[i+1]][0]]
                                        y_coords = [positions[route[i]][1], positions[route[i+1]][1]]
                                        ax.plot(x_coords, y_coords, color=color, linewidth=2.5, alpha=0.8, zorder=2)
                                    
                                    # Compter les chauffeurs (au moins 1 par route active)
                                    if len(route) > 2:  # Route avec au moins 1 client
                                        period_drivers += 1
                                        period_working_hours += driving_time
                    
                    # Afficher les nœuds
                    # Dépôt (numéro 0)
                    ax.plot(0, 0, 'o', color='red', markersize=25, label='Dépôt (0)', zorder=5, 
                           markeredgecolor='darkred', markeredgewidth=2)
                    ax.text(0, -0.5, '0', ha='center', va='top', fontsize=12, fontweight='bold', 
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red', linewidth=1.5))
                    
                    # Clients (numéros 1 à N-1)
                    for i in range(1, N):
                        x, y = positions[i]
                        ax.plot(x, y, 'o', color='lightblue', markersize=22, 
                               markeredgecolor='navy', markeredgewidth=2, zorder=4)
                        ax.text(x, y-0.6, str(i), ha='center', va='top', fontsize=11, fontweight='bold',
                               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='navy', linewidth=1))
                    
                    # Légende des véhicules
                    legend_elements = [plt.Line2D([0], [0], color='red', linewidth=0, marker='o', 
                                                   markersize=10, label='Dépôt (0)')]
                    
                    if isinstance(solution, list) and period_idx < len(solution):
                        period_routes = solution[period_idx]
                        if isinstance(period_routes, list):
                            for vehicle_idx in range(len(period_routes)):
                                route_data = period_routes[vehicle_idx]
                                route = route_data.get('route', []) if isinstance(route_data, dict) else route_data
                                
                                if isinstance(route, (list, tuple)) and len(route) > 2:  # Route active
                                    color = colors[vehicle_idx % len(colors)]
                                    legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=2.5, 
                                                                      label=f'Véhicule {vehicle_idx + 1}'))
                    
                    ax.legend(handles=legend_elements, loc='upper right', fontsize=10, framealpha=0.95)
                    
                    # Mettre à jour les totaux
                    total_drivers += period_drivers
                    total_working_hours += period_working_hours
                    
                    # Configuration de l'axes
                    ax.set_xlim(-7, 7)
                    ax.set_ylim(-7, 7)
                    ax.set_aspect('equal')
                    ax.grid(True, alpha=0.2, linestyle='--')
                    ax.set_xlabel('X (km)', fontsize=10)
                    ax.set_ylabel('Y (km)', fontsize=10)
                    
                    # Titre avec infos de la période
                    title = f'Période {period_idx + 1}\n'
                    title += f'Chauffeurs: {period_drivers} | Heures: {period_working_hours:.1f}h'
                    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
                
                # Titre général de la figure
                fig.suptitle(f'{instance_name.upper()} - {approach_name}\n' +
                            f'Routes par Période (Nœuds numérotés | Total: {total_drivers} chauffeurs, {total_working_hours:.1f}h travaillées)',
                            fontsize=14, fontweight='bold', y=0.995)
                
                plt.tight_layout(rect=[0, 0, 1, 0.97])
                ALL_FIGURES.append((fig, f"{instance_name} - {approach_name} - Routes Détaillées"))
                print(f"   ✅ Visualisation créée: {approach_name} - {instance_name}")
                print(f"      └─ Total: {total_drivers} chauffeurs, {total_working_hours:.1f} heures travaillées")
                
            except Exception as e:
                print(f"   ⚠️ Erreur pour {approach_name} - {instance_name}: {str(e)}")
                import traceback
                traceback.print_exc()


def afficher_toutes_les_figures():
    """
    Affiche et sauvegarde automatiquement toutes les figures stockées dans ALL_FIGURES.
    Les figures sont sauvegardées dans le dossier 'figures_resultats'.
    """
    global ALL_FIGURES
    
    if not ALL_FIGURES:
        print("\n⚠️ Aucune figure à afficher.")
        return
    
    # Créer le dossier pour les figures s'il n'existe pas
    figures_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'figures_resultats')
    if not os.path.exists(figures_dir):
        os.makedirs(figures_dir)
        print(f"\n📁 Dossier créé : {figures_dir}")
    
    print("\n" + "="*120)
    print("\n" + "▬"*100)
    print("📊 SAUVEGARDE ET AFFICHAGE DES FIGURES GÉNÉRÉES")
    print("▬"*100)
    print("="*120)
    print(f"\n📊 Nombre total de figures générées : {len(ALL_FIGURES)}")
    print(f"📁 Dossier de sauvegarde : {figures_dir}")
    print("\n📌 Liste des figures :")
    for idx, (fig, title) in enumerate(ALL_FIGURES, 1):
        print(f"   {idx}. {title}")
    
    print("\n💾 Sauvegarde automatique des figures...")
    print("="*120)
    
    # Sauvegarder et afficher chaque figure
    saved_files = []
    for idx, (fig, title) in enumerate(ALL_FIGURES, 1):
        # Nettoyer le titre pour le nom de fichier
        safe_title = "".join(c if c.isalnum() or c in (' ', '-', '_') else '_' for c in title)
        safe_title = safe_title.replace(' ', '_')
        
        # Créer le nom de fichier avec numéro et timestamp
        filename = f"{idx:02d}_{safe_title}.png"
        filepath = os.path.join(figures_dir, filename)
        
        # Sauvegarder la figure
        fig.savefig(filepath, dpi=300, bbox_inches='tight', facecolor='white')
        saved_files.append(filepath)
        print(f"   ✅ [{idx}/{len(ALL_FIGURES)}] Sauvegardée : {filename}")
        
        # Afficher la figure
        plt.show()
    
    print("\n" + "="*120)
    print("✅ TOUTES LES FIGURES ONT ÉTÉ SAUVEGARDÉES ET AFFICHÉES!")
    print("="*120)
    print(f"\n📂 Localisation des fichiers : {figures_dir}")
    print(f"📊 Nombre de fichiers créés : {len(saved_files)}")
    print(f"\n💡 Conseil : Les figures sont enregistrées en haute résolution (300 DPI) au format PNG.")
    print("="*120)



# ============================================================================================================
# FONCTIONS DE CALCUL DE MÉTRIQUES POUR LES FRONTS DE PARETO
# ============================================================================================================

def calculate_hypervolume(pareto_front, reference_point=None):
    """
    Calcule l'hypervolume du front de Pareto.
    L'hypervolume mesure le volume d'espace objectif couvert par le front.
    """
    if not pareto_front:
        return 0.0
    
    points = np.array([ind.fitness.values for ind in pareto_front])
    
    if reference_point is None:
        reference_point = np.max(points, axis=0) * 1.1
    
    if points.shape[1] == 2:
        sorted_points = points[np.argsort(points[:, 0])]
        hypervolume = 0.0
        prev_y = reference_point[1]
        
        for point in sorted_points:
            width = reference_point[0] - point[0]
            height = prev_y - point[1]
            hypervolume += width * height
            prev_y = point[1]
        
        return hypervolume
    else:
        return np.prod(np.max(points, axis=0) - np.min(points, axis=0))


def calculate_spacing(pareto_front):
    """
    Calcule l'espacement (spacing) du front de Pareto.
    Mesure l'uniformité de la distribution des solutions.
    Plus petit = distribution plus uniforme.
    """
    if len(pareto_front) < 2:
        return 0.0
    
    points = np.array([ind.fitness.values for ind in pareto_front])
    distances = []
    
    for i in range(len(points)):
        min_dist = float('inf')
        for j in range(len(points)):
            if i != j:
                dist = np.linalg.norm(points[i] - points[j])
                min_dist = min(min_dist, dist)
        distances.append(min_dist)
    
    if distances:
        mean_dist = np.mean(distances)
        spacing = np.sqrt(np.mean([(d - mean_dist) ** 2 for d in distances]))
        return spacing
    
    return 0.0


def calculate_diversity(pareto_front):
    """
    Calcule la diversité du front de Pareto.
    Plus grande la valeur = plus diverse le front.
    """
    if len(pareto_front) < 2:
        return 0.0
    
    points = np.array([ind.fitness.values for ind in pareto_front])
    min_vals = np.min(points, axis=0)
    max_vals = np.max(points, axis=0)
    ranges = max_vals - min_vals
    
    ranges = np.where(ranges == 0, 1, ranges)
    normalized_points = (points - min_vals) / ranges
    
    diversity = 0.0
    for i in range(len(normalized_points)):
        for j in range(i + 1, len(normalized_points)):
            dist = np.linalg.norm(normalized_points[i] - normalized_points[j])
            diversity += dist
    
    n_pairs = len(pareto_front) * (len(pareto_front) - 1) / 2
    diversity = diversity / n_pairs if n_pairs > 0 else 0
    
    return diversity


def calculate_gd(pareto_front, reference_front=None):
    """
    Calcule la Generational Distance (GD) entre le front actuel et une référence.
    """
    if not pareto_front:
        return float('inf')
    
    if reference_front is None:
        reference_front = pareto_front
    
    points = np.array([ind.fitness.values for ind in pareto_front])
    ref_points = np.array([ind.fitness.values if hasattr(ind, 'fitness') 
                          else ind for ind in reference_front])
    
    if len(ref_points) == 0:
        return float('inf')
    
    distances = []
    for point in points:
        min_dist = float('inf')
        for ref_point in ref_points:
            dist = np.linalg.norm(point - ref_point)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)
    
    gd = np.mean(distances) if distances else float('inf')
    return gd


def calculate_igd(pareto_front, reference_front=None):
    """
    Calcule l'Inverted Generational Distance (IGD).
    """
    if not pareto_front or not reference_front:
        return float('inf')
    
    points = np.array([ind.fitness.values for ind in pareto_front])
    ref_points = np.array([ind.fitness.values if hasattr(ind, 'fitness') 
                          else ind for ind in reference_front])
    
    if len(points) == 0 or len(ref_points) == 0:
        return float('inf')
    
    distances = []
    for ref_point in ref_points:
        min_dist = float('inf')
        for point in points:
            dist = np.linalg.norm(ref_point - point)
            min_dist = min(min_dist, dist)
        distances.append(min_dist)
    
    igd = np.mean(distances) if distances else float('inf')
    return igd


def calculate_coverage(pareto_front1, pareto_front2):
    """
    Calcule le coverage (C metric) entre deux fronts de Pareto.
    """
    if not pareto_front2:
        return 0.0
    
    dominated_count = 0
    
    for ind2 in pareto_front2:
        for ind1 in pareto_front1:
            cost1, social1 = ind1.fitness.values
            cost2, social2 = ind2.fitness.values
            
            if (cost1 <= cost2 and social1 <= social2 and 
                (cost1 < cost2 or social1 < social2)):
                dominated_count += 1
                break
    
    coverage = (dominated_count / len(pareto_front2)) * 100
    return coverage


# ============================================================================================================
# FONCTIONS D'ANALYSE DE QUALITÉ DES FRONTS DE PARETO
# ============================================================================================================

def analyze_pareto_quality_comprehensive(results_dict):
    """
    Analyse complète de la qualité du front de Pareto pour les 3 approches.
    Génère un tableau détaillé avec plusieurs métriques.
    """
    
    analysis_results = []
    
    for instance_name, results in results_dict.items():
        # Récupérer les fronts de Pareto des 3 approches
        pareto_nsga2 = results['nsga2']['pareto']
        pareto_lns = results['nsga2_lns_mip']['pareto']
        pareto_decomp = results['nsga2_decomposition']['pareto']
        
        # Analyser les 3 approches
        for approach_name, pareto_front in [
            ('NSGA-II', pareto_nsga2),
            ('NSGA-II + LNS-MIP', pareto_lns),
            ('NSGA-II + Décomposition', pareto_decomp)
        ]:
            metrics = {
                'Instance': instance_name,
                'Approche': approach_name,
                'Taille Front': len(pareto_front),
            }
            
            # Calcul des métriques
            metrics['Hypervolume'] = f"{calculate_hypervolume(pareto_front):.2f}"
            metrics['Spacing'] = f"{calculate_spacing(pareto_front):.4f}"
            metrics['Diversité'] = f"{calculate_diversity(pareto_front):.4f}"
            
            # Coût et impact social min/max
            if pareto_front:
                costs = [ind.fitness.values[0] for ind in pareto_front]
                socials = [ind.fitness.values[1] for ind in pareto_front]
                
                metrics['Coût Min'] = f"{min(costs):.2f}"
                metrics['Coût Max'] = f"{max(costs):.2f}"
                metrics['Social Min'] = f"{min(socials):.2f}"
                metrics['Social Max'] = f"{max(socials):.2f}"
            
            analysis_results.append(metrics)
    
    # Créer le DataFrame
    df_quality = pd.DataFrame(analysis_results)
    
    # Afficher le tableau
    print("\n" + "▬"*80)
    print("📈 TABLEAU D'ANALYSE DE PERFORMANCE - QUALITÉ DES FRONTS DE PARETO")
    print("▬"*80)
    print("\n" + df_quality.to_string(index=False))
    
    return df_quality


def generate_performance_comparison_table(results_dict):
    """
    Génère un tableau de comparaison de performance entre les 3 approches.
    """
    print("\n" + "▬"*80)
    print("📊 TABLEAU COMPARATIF DE PERFORMANCE - 3 APPROCHES")
    print("▬"*80)
    
    comparison_data = []
    
    for instance_name, results in results_dict.items():
        nsga2_vals = results['nsga2']['best_values']
        lns_vals = results['nsga2_lns_mip']['best_values']
        decomp_vals = results['nsga2_decomposition']['best_values']
        gurobi_vals = results.get('gurobi', (0, 0))
        
        # Déterminer la meilleure approche pour le coût
        approaches_cost = {
            'NSGA-II': nsga2_vals[0],
            'LNS-MIP': lns_vals[0],
            'Décomposition': decomp_vals[0]
        }
        best_cost_approach = min(approaches_cost, key=approaches_cost.get)
        
        # Déterminer la meilleure approche pour le social
        approaches_social = {
            'NSGA-II': nsga2_vals[1],
            'LNS-MIP': lns_vals[1],
            'Décomposition': decomp_vals[1]
        }
        best_social_approach = min(approaches_social, key=approaches_social.get)
        
        comparison_data.append({
            'Instance': instance_name,
            'Métrique': 'COÛT',
            'NSGA-II': f"{nsga2_vals[0]:.2f}",
            'LNS-MIP': f"{lns_vals[0]:.2f}",
            'Décomposition': f"{decomp_vals[0]:.2f}",
            'Gurobi': f"{gurobi_vals[0]:.2f}" if gurobi_vals != (0, 0) else "N/A",
            '🏆 Meilleur': best_cost_approach
        })
        
        comparison_data.append({
            'Instance': instance_name,
            'Métrique': 'SOCIAL',
            'NSGA-II': f"{nsga2_vals[1]:.2f}",
            'LNS-MIP': f"{lns_vals[1]:.2f}",
            'Décomposition': f"{decomp_vals[1]:.2f}",
            'Gurobi': f"{gurobi_vals[1]:.2f}" if gurobi_vals != (0, 0) else "N/A",
            '🏆 Meilleur': best_social_approach
        })
    
    df = pd.DataFrame(comparison_data)
    print("\n" + df.to_string(index=False))
    print("\n" + "▬"*80)
    
    return df














# ============================================================================================================
if __name__ == "__main__":
    # ========== REDIRECTION DE TOUTES LES SORTIES VERS UN FICHIER ==========
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"output_console_{timestamp}.txt"
    tee = TeeOutput(log_filename)
    sys.stdout = tee
    
    # Dictionnaire pour stocker tous les résultats
    all_instances_results = {}
    
    # Boucler sur toutes les instances
    for instance_name in INSTANCES.keys():
        print("\n" + "="*120)
        print(f"╔═══ TRAITEMENT DE L'INSTANCE: {instance_name.upper()} ═══╗")
        print("="*120)
        
        # Charger l'instance courante
        load_instance(instance_name)
        
        # Exécuter les deux métaheuristiques sur cette instance
        results = main()
        
        if results:
            all_instances_results[instance_name] = results
            print(f"\n✅ Instance {instance_name} terminée avec succès!")
        else:
            print(f"\n❌ Erreur lors du traitement de {instance_name}")
    
    
    # Calculer et afficher les statistiques globales
    if all_instances_results:
        print("\n" + "▬"*120)
        print("📊 STATISTIQUES GLOBALES - COMPARAISON DES 3 MATHEURISTIQUES")
        print("▬"*120)
        
        # Tableau 1: Analyse de performance détaillée
        df_quality = analyze_pareto_quality_comprehensive(all_instances_results)
        
        # Tableau 2: Comparaison de performance
        df_comparison = generate_performance_comparison_table(all_instances_results)
        
        # Tableau 3: Décomposition des coûts
        df_cost_breakdown = generate_cost_breakdown_comparison(all_instances_results)
        
        # Sauvegarder les tableaux d'analyse
        quality_filename = f"analyse_qualite_fronts_{timestamp}.csv"
        df_quality.to_csv(quality_filename, index=False, encoding='utf-8-sig')
        
        comparison_filename = f"comparaison_performance_{timestamp}.csv"
        df_comparison.to_csv(comparison_filename, index=False, encoding='utf-8-sig')
        
        cost_breakdown_filename = f"decomposition_couts_{timestamp}.csv"
        df_cost_breakdown.to_csv(cost_breakdown_filename, index=False, encoding='utf-8-sig')
        
        print(f"\n💾 Fichiers d'analyse sauvegardés:")
        print(f"   • {quality_filename}")
        print(f"   • {comparison_filename}")
        print(f"   • {cost_breakdown_filename}")
        
        print("\n" + "="*180)
        print("✅ TOUS LES TABLEAUX ONT ÉTÉ GÉNÉRÉS AVEC SUCCÈS!")
        print("="*180)
    
    # Fermer le fichier de log et restaurer stdout
    sys.stdout = tee.terminal
    tee.close()
    
    print(f"\n✅ Fichier de sortie console créé: {log_filename}")
    
    # ========== VISUALISATION GRAPHIQUE DES ROUTES ==========
    # Créer les visualisations graphiques des routes (2x2 périodes)
    # ⚠️ DÉSACTIVÉ - Utiliser visualiser_routes_avec_onglets() à la place
    # try:
    #     visualizer_routes_graphiques(all_instances_results, INSTANCES)
    #     print("\n✅ Visualisations graphiques des routes générées!")
    # except Exception as e:
    #     print(f"\n⚠️ Erreur lors de la génération des visualisations graphiques: {str(e)}")
    
    # ========== VISUALISATIONS DÉTAILLÉES AVEC ONGLETS (Nouveau) ==========
    # Créer les visualisations avec onglets par méthode (nœuds numérotés + chauffeurs + heures)
    try:
        visualiser_routes_avec_onglets(all_instances_results, INSTANCES)
        print("\n✅ Visualisations détaillées avec onglets générées!")
    except Exception as e:
        print(f"\n⚠️ Erreur lors de la génération des visualisations détaillées: {str(e)}")
    
    # ========== AFFICHAGE DES ROUTES DE COMPARAISON ==========
    # Afficher les routes choisies par chaque méthode
    try:
        afficher_routes_comparaison(all_instances_results, INSTANCES)
        print("\n✅ Routes de comparaison affichées!")
    except Exception as e:
        print(f"\n⚠️ Erreur lors de l'affichage des routes: {str(e)}")
    
    # ========== AFFICHAGE DE TOUTES LES FIGURES À LA FIN ==========
    afficher_toutes_les_figures()

