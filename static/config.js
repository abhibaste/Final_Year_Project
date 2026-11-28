// Firebase Configuration - Actual Project Credentials
const firebaseConfig = {
    apiKey: "AIzaSyB055eqbUuALhatt37LyaNEWsbbX3k3pX-",
    authDomain: "trafficsignal-10919.firebaseapp.com",
    projectId: "trafficsignal-10919",
    storageBucket: "trafficsignal-10919.appspot.com",
    messagingSenderId: "185845328537",
    appId: "1:185845328537:web:8b443863fcf0bf2bc94e14"
};

// Initialize Firebase (Compat Version)
firebase.initializeApp(firebaseConfig);
const db = firebase.firestore();

console.log("Firebase initialized successfully!");